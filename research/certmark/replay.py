"""Small predeclared replay. No new model calls, no claims about fluency."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from research.certmark.channel import Reader, Writer, check_source, summarize
from research.paired_prose.evaluate import forced
from research.walsh_clock.replay import SEED, decode_prefix, inputs, save
from wassermark.local_race import LocalRace
from wassermark.qwen25 import MASK
from wassermark.walsh_local import LocalClasses, WalshLocal
from wassermark.wordcode import lexical_text, words

LENGTHS = (128,320)
MODES = ('raw','words','count','walsh')


def visible_with_separators(pieces, sep, length):
    result, remaining = [], length
    for j, piece in enumerate(pieces):
        if j:
            result.extend(sep)
        part = piece[:remaining]
        result.extend(part)
        remaining -= len(part)
        if not remaining:
            return result
    raise ValueError('incomplete replay')


def generate(tok, data, writer):
    pieces, history = [], []
    sep = tok.encode(' ',add_special_tokens=False).ids
    off_prefix = 0
    for ids, prob, order in data:
        out = [MASK]*len(ids)
        for t in order:
            prefix = history+out[:t]
            off_prefix += int(MASK in prefix)
            out[t] = writer.draw(prob[t],ids[t],prefix)
        pieces.append(out)
        history.extend(out+sep)
        if sum(map(len,pieces)) >= max(LENGTHS):
            break
    return pieces,sep,off_prefix


def measure(f):
    tic = time.process_time_ns()
    v = f()
    return v, (time.process_time_ns()-tic)/1.e6


def views(tok, current, reader, mode, text, raw):
    typed = lexical_text(text).upper().replace(' ','   ')
    ids = current.ids(text)
    if current.ids(typed) != ids:
        raise AssertionError('not invariant to retyping')
    edited = dict(forced(text,current))['forced_50']
    after = current.ids(edited)
    if len(after) == len(ids):
        raise AssertionError('forced edit did not change length')
    nwords = len(words(text))
    if mode == 'walsh':
        clean, cost = measure(lambda:reader.detect(text))
        if reader.detect(typed) != clean:
            raise AssertionError('different retyping outcomes')
        return dict(words=nwords, units=clean.units, ms=cost, clean=asdict(clean),
                    forced=asdict(reader.detect(edited)))
    # Charge all preprocessing and the same lexical projection as the Walsh reader.
    def once():
        t = current.ids(text)
        score, n = reader.scores(t)
        return summarize(score,n,len(words(text))),score,n
    (result,score,n),cost = measure(once)
    report = dict(words=nwords,units=n,ms=cost,clean=asdict(result.decision),
                  certificate=result.certificate)
    if not reader.count:
        (ref,refn),ms = measure(lambda:reader.upstream(ids))
        report['author_scores_ms'] = ms
        if n != refn or not np.array_equal(score,ref):
            raise AssertionError('wrong official score')
    if mode == 'raw':
        native = reader.evaluate(raw,nwords,verify=True)
        report.update(native=asdict(native.decision),native_certificate=native.certificate)
    final = reader.evaluate(after,len(words(edited)))
    report.update(forced=asdict(final.decision),forced_certificate=final.certificate)
    return report


def one(tok, group, data, bits, i, mode):
    seeds = np.random.SeedSequence([SEED,group,bits,i]).spawn(4)
    field, payload, rng, _ = map(np.random.default_rng,seeds)
    key = field.bytes(32)
    k = int.from_bytes(key[:4],'little') & ((1<<31)-1)
    message = int(payload.integers(1<<bits))
    current = LocalRace(tok,key)
    if mode == 'walsh':
        classes = LocalClasses(tok)
        writer = WalshLocal(classes,key,bits=bits,message=message).sampler(rng)
        reader = WalshLocal(classes,key,bits=bits)
    else:
        writer = Writer(tok,mode,k,bits,message,rng,[1,2,3],synthetic_tail=True)
        reader = Reader(k,bits,count=mode=='count')
    pieces, sep, off = generate(tok,data,writer)
    result = dict(message=message,off_prefix=off,views={})
    for length in LENGTHS:
        text, ids = decode_prefix(tok,pieces,length)
        raw = visible_with_separators(pieces,sep,length)
        if tok.decode(raw,skip_special_tokens=False) != text:
            raise AssertionError('separator alignment failed')
        result['views'][str(length)] = views(tok,current,reader,mode,text,raw)
    return result


def summarize_group(rows, bits):
    out = {}
    for length in map(str,LENGTHS):
        views = [r['views'][length] for r in rows]
        expect = [r['message'] for r in rows]
        d = dict(n=len(rows),median_ms=float(np.median([v['ms'] for v in views])),
                 mean_units=float(np.mean([v['units'] for v in views])))
        if 'author_scores_ms' in views[0]:
            d['author_scores_ms'] = float(np.median([v['author_scores_ms'] for v in views]))
        for name in ('clean','forced','native'):
            if name not in views[0]:
                continue
            r = [v[name] for v in views]
            ok = [q['guess'] == t for q,t in zip(r,expect,strict=True)]
            stats = dict(top=sum(ok), bit_errors=sum((q['guess']^t).bit_count()
                         for q,t in zip(r,expect,strict=True)), bits=bits*len(rows))
            for alpha in (.01,.001):
                passed = [q['p'] <= alpha and q['tied'] == 1 for q in r]
                correct = sum(a and b for a,b in zip(ok,passed,strict=True))
                stats[str(alpha)] = dict(right=correct,wrong=sum(passed)-correct)
                key = 'certificate' if name == 'clean' else name+'_certificate'
                if key in views[0]:
                    stats[str(alpha)]['author_accept'] = sum(v[key] <= alpha for v in views)
            d[name] = stats
        out[length] = d
    return out


def run(tokenizer,trace,extended,out):
    groups,checks = inputs(tokenizer,trace,extended)
    tok = Tokenizer.from_file(str(tokenizer))
    result = dict(sha256=checks,author_sha256=check_source(),seed=SEED,groups={})
    # Deterministic short calibration of the null tail cache; no answers or timings.
    from wassermark.walsh_clock import LAW
    LAW.sf(440,440)
    for bits in (8,16):
        for j,(group,data) in enumerate(groups):
            row = {}
            for mode in MODES:
                records = [one(tok,j,data,bits,i,mode) for i in range(4)]
                row[mode] = summarize_group(records,bits)
            result['groups'][f'{group}-{bits}'] = row
            save(out,result)
            print(group,bits,'ok',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer','trace','extended','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
