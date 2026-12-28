"""Model-independent CertMark readout with R3 cleaning, edits and quality gates."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.special import gammaincc

from research.certmark import blind
from research.certmark.channel import Reader, WIDTHS, domain
from research.certmark.generate import ARMS
from research.grounded_prose import evaluate as r3
from research.joint_payload.negative import ALPHAS, load
from research.paired_prose.evaluate import variants
from research.walsh_clock.r2s import secret
from wassermark.local_race import LocalRace
from wassermark.prose_payload import select
from wassermark.walsh_clock import Decoding
from wassermark.wordcode import MIN_WORDS, words

R3_RESULTS = Path(__file__).parents[1]/'grounded_prose/results.json'


def presence(local,text):
    observed = local.detect(text)
    n = observed['units']
    if observed['count'] < MIN_WORDS or not n:
        return Decoding(0,1.,1,0,0)
    return Decoding(0,float(gammaincc(n,observed['s1'])),1,n,n)


def classify(candidates,b,v,alpha,plain):
    z = select(candidates,alpha=alpha)
    if not z.detected:
        return 'silent','none'
    if plain:
        return 'false',str(z.bits)
    if (b,v)==(z.bits,z.value):
        return 'right','none'
    return 'wrong','wrong_mode' if b != z.bits else 'wrong_number'


def known(result,value,alpha, *, author=False):
    d = result.decision
    p = result.certificate if author else d.p
    if p>alpha or (not author and d.tied != 1):
        return 'silent'
    return 'right' if d.guess == value else 'wrong'


def decisions(row,local,readers,text,cache,*,verify=False):
    b,v = row['bits'],row['payload']
    ids = local.ids(text)
    w = len(words(text))
    results = {k:reader.evaluate(ids,w,cache=cache[k],verify=verify)
               for k,reader in readers.items()}
    candidates = {0:presence(local,text), **{k:r.decision for k,r in results.items()}}
    for a in ALPHAS:
        label,detail = classify(candidates,b,v,a,row['arm']=='plain')
        yield 'joint',str(a),label,detail
        if b:
            yield 'known',str(a),known(results[b],v,a),'none'
            yield 'author',str(a),known(results[b],v,a,author=True),'none'
    if b:
        d = candidates[b]
        yield 'guess','1.0',known(results[b],v,1.),'none'
        yield 'bits','1.0',str((d.guess^v).bit_count()),str(b)


def increment(scores,entries,strict,view):
    for name,alpha,status,detail in entries:
        d = scores.setdefault(name,{}).setdefault(alpha,{}).setdefault(view,Counter())
        if name.endswith('bits'):
            d.update({'n':1,'errors':int(status),'bits':int(detail)})
        else:
            d.update({'n':1,status:1,'strict_right':int(status=='right' and strict)})
            if detail != 'none':
                d[detail] += 1


def additional_raw(row,local,reader):
    w = len(words(row['text']))
    result = {}
    for kind,ids in [('native',row['ids']),
                     ('display',local.tok.encode(row['text'],add_special_tokens=False).ids)]:
        r = reader.evaluate(ids,w,verify=True)
        for a in ALPHAS:
            for tag,official in [('known',False),('author',True)]:
                result[kind+'_'+tag,str(a)] = known(r,row['payload'],a,author=official)
        result[kind+'_guess','1.0'] = known(r,row['payload'],1.)
        yield kind+'_bits','1.0',str((r.decision.guess^row['payload']).bit_count()),str(row['bits'])
    for (name,alpha),status in result.items():
        yield name,alpha,status,'none'


def assess(row,grade,local,readers,*,verify=True):
    scores = {}
    strict = grade.startswith('22')
    cache = {bits:{} for bits in readers}
    original = None
    original_ids = local.ids(row['text'])
    for name,text in variants(row['text'],local):
        group = name.split('_')[0]
        if group == 'forced' and original_ids:
            blind.r3.check(len(local.ids(text)) != len(original_ids),'unchanged forced length')
        trial = list(decisions(row,local,readers,text,cache,verify=verify and group=='clean'))
        if group == 'clean':
            original = trial
        elif group == 'typed':
            blind.r3.check(trial == original and local.ids(text)==original_ids,'typed inconsistency')
        increment(scores,trial,strict,group)
    if row['channel']=='raw':
        increment(scores,additional_raw(row,local,readers[row['bits']]),strict,'clean')
    blind.r3.check(sum(d['n'] for d in scores['joint']['0.01'].values())==22,
                   'missing one-word transformations')
    return dict(grade=grade,strict=strict,rich=grade=='222',words=len(words(row['text'])),scores=scores)


def run(tok,data,folder,grades,reference,out):
    _,rows,sums,meta = blind.records(tok,data,folder)
    g = blind.ratings(grades)
    check = blind.r3.check
    check(set(g)==set(rows),'grade mapping')
    _,earlier,digests,session = blind.r3.records(tok,data,reference)
    prior = json.loads(R3_RESULTS.read_text())
    check(digests == prior['inputs'] and session == prior['session'],'R3 controls changed')
    for family in r3.MODELS:
        m = meta['models'][family]
        old = session['models'][family]
        check(all(m[k]==old[k] for k in ('revision','weights','tensors','cache','family','name')),
              'mismatched model')
        for arm in ('plain','local'):
            for i,grade in enumerate(prior['models'][family][arm]['grades']):
                key = family,arm,i
                g[key],rows[key] = grade,earlier[key]
    tokenizer = load(tok)
    local = {k:LocalRace(tokenizer,secret(k)) for k in r3.KEYS}
    readers = {k:{b:Reader(domain(k,b),b) for b in WIDTHS} for k in r3.KEYS}
    report = dict(data=r3.digest(data),inputs=sums,session=meta,grades_sha256=r3.digest(grades),
                  reference=digests,r3_grades_sha256=prior['grades_sha256'],models={})
    for f in r3.MODELS:
        by_arm = report['models'][f] = {}
        for arm in ('plain','local',*ARMS):
            batch = [rows[f,arm,i] for i in range(6)]
            stats = [assess(r,g[f,arm,i],local[r['key']],readers[r['key']]) for i,r in enumerate(batch)]
            result = by_arm[arm] = r3.combine(stats)
            result['telemetry'] = r3.telemetry(batch)
            if arm in ARMS:
                totals = result['alignment'] = {}
                for tag in ('off_prefix','aligned','skipped','repeated','single','aligned_native'):
                    totals[tag] = sum(r[tag] for r in batch) if batch[0][tag] is not None else None
                scores = result['scores']['joint']['0.01']
                result['pass'] = r3.gate(result['strict'],by_arm['plain']['strict'],
                                         scores['clean'],scores['forced'])
            else:
                check(result['telemetry']==prior['models'][f][arm]['telemetry'],'reference telemetry')
            print(f,arm,result['strict'],result.get('pass'),flush=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tok','data','folder','grades','reference','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
