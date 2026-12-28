"""Resimulate alternative S14 message tapes conditional on real S5-L generations."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np

from research.joint_payload.negative import ALPHAS, load
from research.local_reliability.negative import profiles
from research.local_reliability.score import event_data, truth
from research.paired_prose.evaluate import forced
from research.qwen7.records import load as check_large
from research.walsh_clock.r2s import KEYS, secret
from wassermark.prose_payload import ProsePayload, select
from wassermark.wordcode import words
from .core import evaluate, identifier, labels, translate

SIM_SEEDS=(3613,3631,3659)


def views(row,reader):
    text=row['text']
    yield 'clean',text
    for _,s in forced(text,reader.local):
        yield 'forced',s
    w=words(text)
    for n in (64,96,128,160,192):
        if len(w)>=n:
            yield 'p'+str(n),' '.join(w[:n])


def observe(row,reader,text,prof):
    b,v=row['bits'],row['payload']
    pilot,groups=event_data(reader,text)
    sample=groups[b]
    syms=truth(sample.signs,sample.labels,v)
    cells=reader.classes.histogram(text)
    if len(cells)!=len(syms):
        raise ValueError('wrong addresses')
    result=[]
    for name in ('base','by_word'):
        scores={0:pilot,**{w:e.decode(prof[name])[0] for w,e in groups.items()}}
        for alpha in ALPHAS:
            z=select(scores,alpha=alpha)
            mark='absent' if not z.detected else 'right' if (z.bits,z.value)==(b,v) else 'wrong'
            result.append((name,None,alpha,mark))
    code=identifier(b,v)
    for seed in SIM_SEEDS:
        mat=labels(cells,seed,row['key'])
        for k in (0,1,2):
            mat[:,5-k:]=0
            origin=translate(syms,mat,code)
            z=evaluate(origin,mat,sample.kind,k,prof['by_word'])
            for alpha in ALPHAS:
                result.append((str(k),seed,alpha,z.status(b,v,alpha)))
    return result


def summarize(rows,readers,prof):
    stats={}
    trials=[]
    t0=time.process_time()
    for i,r in enumerate(rows):
        meta={k:r[k] for k in ('model','bits','payload','source','key')}
        reader=readers[r['key']]
        by_view=[]
        for action,text in views(r,reader):
            results=observe(r,reader,text,prof)
            for name,seed,alpha,status in results:
                c=stats.setdefault(str(alpha),{}).setdefault(name,{}).setdefault(action,Counter())
                c['n']+=1
                c[status]+=1
                c['found']+=int(status!='absent')
            if action=='clean':
                by_view.append(results)
        trials.append({**meta,'clean':by_view[0]})
        if i%4==0:
            print(i+1,round(time.process_time()-t0,2),'CPU seconds',flush=True)
    ref,z=stats['0.01']['0'],stats['0.01']['1']
    reps=len(SIM_SEEDS)
    def delta(k,metric):
        return (z[k][metric]-ref[k][metric])/reps
    checks=dict(original=delta('clean','found')>=4 and delta('clean','right')>=-3 and
                delta('clean','wrong')<=0,
                prefix=delta('p128','found')>=4 and delta('p128','right')>=-1 and
                z['clean']['right']>=.75*ref['clean']['right'] and delta('p128','wrong')<=0 and
                delta('clean','wrong')<=0)
    return dict(results=stats,rows=trials,criteria=checks,gate=any(checks.values()),
                cpu_seconds=time.process_time()-t0)


def run(root,tok,data,out):
    _,_,large,sha=check_large(tok,data,root/'qwen7-prose-v1/qwen7')
    rows=[r for r in large.values() if r['arm'] in ('local8','local16')]
    if len(rows)!=24:
        raise ValueError('incomplete evaluation set')
    tokenizer=load(tok)
    readers={k:ProsePayload(tokenizer,secret(k)) for k in KEYS}
    report=summarize(rows,readers,profiles())
    report.update(digests=sha,seeds=SIM_SEEDS)
    for name,views_ in report['results']['0.01'].items():
        print(name,[(k,d['n'],d['found'],d['right'],d['wrong']) for k,d in views_.items()],flush=True)
    print(report['criteria'],flush=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','tok','data','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
