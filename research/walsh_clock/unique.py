"""Diagnostic uniqueness gate for the joint Local / S5-L8 / S5-L16 reader."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import time

import numpy as np
from scipy.special import gammaincc

from research.paired_prose.evaluate import variants
from research.qwen7.records import FAMILIES, load
from research.walsh_clock.answers import check
from research.walsh_clock.r2s import secret
from wassermark.prose_payload import ProsePayload, select
from wassermark.walsh_clock import Decoding, decide, scores, tail
from wassermark.wordcode import MIN_WORDS, words

ALPHAS = (.01, .001)
ARMS = ('plain', 'local', 'local8', 'local16')
PREFIX = (64,96,128,160,192)


@dataclass(frozen=True)
class Two:
    """The best Decoding in a family and the runner-up's family-adjusted p."""
    winner: Decoding
    second_p: float


def strongest(values, n, terms):
    win = decide(values, units=n, types=n, count_words=terms)
    # Test with multiplicity, including ties. No need to sort 65,536 values.
    second = int(np.partition(values, len(values)-2)[-2]) if win.tied == 1 else int(values[win.guess])
    p = min(1., len(values)*tail(n, second)) if n and terms >= MIN_WORDS else 1.
    check(win.p <= p, 'Nonmonotone second-place p')
    return Two(win,p)


def scan(reader, text):
    event = reader.local.detect(text)
    n, terms = event['units'], event['count']
    if terms < MIN_WORDS:
        return {b:Two(Decoding(0,1.,1,0,0),1.) for b in (0,8,16)}
    p = float(gammaincc(n, event['s1']))
    results = {0:Two(Decoding(0,p,1,n,n), 1.)}
    hist = reader.classes.histogram(text)
    check(len(hist)==n, 'Unequal canonical counts')
    for b in (8,16):
        s, a = reader.encoders[b].tables(hist)
        results[b] = strongest(scores(s,a,b), n, terms)
    return results


def release(pairs, level):
    baseline = select({b:pair.winner for b,pair in pairs.items()}, alpha=level)
    guess = (baseline.bits,baseline.value) if baseline.detected else None
    eligible = [b for b,pair in pairs.items() if 3*pair.winner.p<=level]
    same = any(3*pair.second_p<=level for pair in pairs.values())
    different = len(eligible)>1
    unique = guess if not (same or different) else None
    if len(eligible)==1 and not same:
        check(guess is not None, 'A unique significant winner must pass the official reader')
    return guess, unique, same, different


def target(row):
    if row['arm']=='plain':
        return None
    if row['arm']=='local':
        return (0,None)
    return (row['bits'],row['payload'])


def observe(pairs, truth, level):
    usual, unique, same, different = release(pairs, level)
    def grade(x):
        return 'refusal' if x is None else 'correct' if x==truth else 'error'
    return grade(usual),grade(unique),same,different


def summarize(rows):
    result = dict(n=len(rows), second_same=sum(r[2] for r in rows),
                  second_different=sum(r[3] for r in rows),
                  conflict=sum(r[2] or r[3] for r in rows),
                  lost=sum(r[0]=='correct' and r[1]=='refusal' for r in rows),
                  prevented=sum(r[0]=='error' and r[1]=='refusal' for r in rows))
    for j,key in enumerate(('usual','unique')):
        counts = {k:sum(r[j]==k for r in rows) for k in ('correct','error','refusal')}
        denominator = counts['correct']+counts['error']
        counts['error_fraction'] = counts['error']/denominator if denominator else None
        result[key] = counts
    return result


def examples(row, reader):
    text = row['text']
    yield from variants(text, reader.local)
    terms = words(text)
    for k in PREFIX:
        if len(terms)>=k:
            yield 'prefix'+str(k), ' '.join(terms[:k])


def evaluate(tok, records):
    result, duration = {}, []
    for family in FAMILIES:
        result[family] = {}
        for arm in ARMS:
            tested = {str(a):defaultdict(list) for a in ALPHAS}
            for i in range(6):
                row = records[family,arm,i]
                reader = ProsePayload(tok,secret(row['key']))
                answer = target(row)
                for name,text in examples(row,reader):
                    before = time.process_time_ns()
                    pairs = scan(reader,text)
                    if name=='clean':
                        duration.append((time.process_time_ns()-before)/1e6)
                        reference = reader.candidates(text)
                        check({k:v.winner for k,v in pairs.items()}==reference,'Reader disagreement')
                        original = pairs
                    if name=='typed':
                        check(pairs==original,'Changed after retyping')
                    for level in ALPHAS:
                        tested[str(level)][name.split('_')[0]].append(observe(pairs,answer,level))
            result[family][arm] = {level:{k:summarize(rows) for k,rows in views.items()}
                                   for level,views in tested.items()}
            print(family,arm,'checked',flush=True)
    return result, statistics.median(duration)


def compare(measures, reference):
    result = json.loads(reference.read_text())
    matches = 0
    for family,arms in measures.items():
        for arm,levels in arms.items():
            for level,views in levels.items():
                for label,row in views.items():
                    expected = result[family][level][arm][label.replace('prefix','p')]
                    check(row['n']==expected['n'] and
                          row['usual']['correct']==expected.get('right',0) and
                          row['usual']['refusal']==expected.get('silent',0) and
                          row['usual']['error']==expected.get('wrong',0)+expected.get('false',0),
                          'Reference mismatch')
                    matches += 1
    return matches


def run(tokenizer, data, folder, out, *, r2l=None, reference=None):
    tok, _, records, spec = load(tokenizer,data,folder,r2l)
    measures, ms = evaluate(tok,records)
    results = dict(sha256=spec['sha256'], limit=spec['limit'], median_ms=ms, groups=measures)
    if reference is not None:
        print('Matched aggregates:', compare(measures, reference))
    out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer','data','folder','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--r2l',type=Path)
    p.add_argument('--reference',type=Path)
    run(**vars(p.parse_args()))
