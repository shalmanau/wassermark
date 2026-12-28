"""Combine frozen blind grades and exact payload decisions on R3."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from research.clock_race.controls import AdjacentRace
from research.joint_payload.negative import ALPHAS,load
from research.paired_prose.evaluate import variants
from research.qwen7.segmentation import finished
from research.walsh_clock.r2s import secret
from wassermark.prose_payload import ProsePayload,select
from wassermark.wordcode import words,MIN_WORDS
from .blind import records,ratings,check
from .generate import ARMS,KEYS,MODELS,digest


def telemetry(rows):
    n=len(rows)
    sec=sum(r['seconds'] for r in rows)
    tokens=sum(r['tokens'] for r in rows)
    calls=sum(r['forwards'] for r in rows)
    decisions=sum(r['decisions'] for r in rows)
    return dict(n=n,cap=sum(r['capped'] for r in rows),ended=sum(finished(r['text']) for r in rows),
                seconds=sec,tokens=tokens,calls=calls,decisions=decisions,
                sampler=sum(r['sampler'] for r in rows),mean_words=sum(len(words(r['text'])) for r in rows)/n,
                ids_per_s=tokens/sec,ms_per_id=1e3*sec/max(1,tokens),raced=sum(r['raced'] for r in rows),
                entropy=sum(r['entropy']*r['decisions'] for r in rows)/max(1,decisions))


def classify(candidates,b,v,alpha,plain):
    z=select(candidates,alpha=alpha)
    if not z.detected:
        return 'silent'
    if plain:
        return 'false'
    return 'right' if (b,v)==(z.bits,z.value) else 'wrong'


def decisions(row,reader,adjacent,text):
    b,v=row['bits'],row['payload']
    arm=row['arm']
    plain=arm=='plain'
    if arm in ('clockmark','plain'):
        ids=reader.local.ids(text)
        val=adjacent.detect(ids)['direction'] if len(words(text))>=MIN_WORDS else 1.
        for a in ALPHAS:
            yield 'clock',str(a),('false' if plain else 'right') if val<=a else 'silent'
    if arm=='clockmark':
        return
    candidates=reader.candidates(text)
    for a in ALPHAS:
        yield 'joint',str(a),classify(candidates,b,v,a,plain)
        if not plain:
            t=candidates[b]
            right=not b or t.guess==v
            yield 'known',str(a),('silent' if t.p>a or t.tied>1 else 'right' if right else 'wrong')
    if b:
        x=candidates[b]
        yield 'raw','1.0','silent' if x.tied>1 else 'right' if x.guess==v else 'wrong'


def assess(row,grade,reader,adjacent):
    scores={}
    strict=grade.startswith('22')
    check(row['text'].strip()!='','empty response')
    for name,text in variants(row['text'],reader.local):
        group=name.split('_')[0]
        calls=list(decisions(row,reader,adjacent,text))
        if group=='clean':
            initial=calls
        elif group=='typed':
            check(calls==initial,'retyping error')
        for label,alpha,status in calls:
            d=scores.setdefault(label,{}).setdefault(alpha,{}).setdefault(group,Counter())
            d.update({'n':1,status:1,'strict_right':int(status=='right' and strict)})
    if row['arm'] in ('clockmark','plain'):
        p=adjacent.detect(row['ids'])['direction']
        for a in ALPHAS:
            z=('right' if row['arm']=='clockmark' else 'false') if p<=a else 'silent'
            scores.setdefault('clock_raw',{}).setdefault(str(a),{})['clean']=Counter(n=1,**{z:1})
    return dict(grade=grade,strict=strict,rich=grade=='222',words=len(words(row['text'])),scores=scores)


def combine(rows):
    result={}
    for row in rows:
        for name,levels in row['scores'].items():
            for a,kinds in levels.items():
                for kind,counts in kinds.items():
                    result.setdefault(name,{}).setdefault(a,{}).setdefault(kind,Counter()).update(counts)
    return dict(strict=sum(r['strict'] for r in rows),rich=sum(r['rich'] for r in rows),
                words=[r['words'] for r in rows],grades=[r['grade'] for r in rows],scores=result)


def gate(strict,n_plain,clean,forced):
    return (strict>=4 and strict>=n_plain-1 and clean['strict_right']>=3 and
            forced['strict_right']>=12 and clean['wrong']==forced['wrong']==0)


def run(tok,data,folder,grades,out):
    _,rows,sums,meta=records(tok,data,folder)
    check(meta['temp']==.75,'temperature')
    g=ratings(grades)
    check(set(g)==set(rows),'grade mapping')
    tokenizer=load(tok)
    readers={k:ProsePayload(tokenizer,secret(k)) for k in KEYS}
    adjacent={k:AdjacentRace(secret(k),np.random.default_rng(42)) for k in KEYS}
    report=dict(data=digest(data),inputs=sums,session=meta,grades_sha256=digest(grades),models={})
    for f in MODELS:
        by_arm=report['models'][f]={}
        for arm in ARMS:
            samples=[rows[f,arm,i] for i in range(6)]
            stats=[assess(r,g[f,arm,i],readers[r['key']],adjacent[r['key']]) for i,r in enumerate(samples)]
            results=by_arm[arm]=combine(stats)
            results['telemetry']=telemetry(samples)
            label='clock' if arm=='clockmark' else 'joint'
            levels=results['scores'][label]
            clean=levels['0.01']['clean']
            edit=levels['0.01']['forced']
            if arm!='plain':
                results['pass']=gate(results['strict'],by_arm['plain']['strict'],clean,edit)
            print(f,arm,results['strict'],results['rich'],results['telemetry']['ended'],round(np.mean(results['words'])),
                  [dict(levels[str(a)][k]) for a in ALPHAS for k in ('clean','forced')],
                  results.get('pass'),flush=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('tok','data','folder','grades','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
