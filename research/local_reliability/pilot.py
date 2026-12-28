"""Fit monotone 32-bin tables on R2S 1.5B and screen against the reused R2-7."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from research.joint_payload.negative import ALPHAS, load
from research.joint_payload.paired import inputs
from research.paired_prose.evaluate import forced
from research.qwen7.records import load as check_large
from research.walsh_clock.r2s import KEYS, secret
from wassermark.prose_payload import ProsePayload, select
from wassermark.wordcode import words
from .score import Q, event_data, profiles, truth


def train(corpus,readers):
    counts=np.zeros((2,Q),dtype=np.int64)
    total=0
    for row in corpus:
        b=row.get('bits',0)
        if b not in (8,16):
            continue
        _,groups=event_data(readers[row['key']],row['text'])
        info=groups[b]
        codes=truth(info.signs,info.labels,row['payload'])
        np.add.at(counts,(info.kind,codes),1)
        total+=1
    if total!=24:
        raise ValueError('incomplete training set')
    return counts


def variants(r,reader):
    text=r['text']
    yield 'clean',text
    for _,s in forced(text,reader.local):
        yield 'forced',s
    w=words(text)
    for n in (64,96,128):
        if len(w)>=n:
            yield f'p{n}',' '.join(w[:n])


def predictions(r,reader,profiles_,views,verify=False):
    for name,text in views:
        presence,info=event_data(reader,text)
        b0=int(r['bits'])
        for label,tables in profiles_.items():
            candidates={0:presence}
            raw=None
            for b,d in info.items():
                target=r['payload'] if b==b0 else None
                candidates[b],s=d.decode(tables,target)
                if s is not None:
                    raw=s
            if verify and label=='base':
                base=reader.candidates(text)
                for b in base:
                    old,new=base[b],candidates[b]
                    if ((old.guess,old.tied)!=(new.guess,new.tied) or
                            not np.isclose(old.p,new.p,rtol=1.e-7,atol=2.e-18)):
                        raise ValueError('legacy reproduction failed')
            for alpha in ALPHAS:
                z=select(candidates,alpha=alpha)
                status=('silent' if not z.detected else 'false' if r['arm']=='plain' else
                        'right' if (z.bits,z.value)==(b0,r['payload']) else 'wrong')
                yield name,label,str(alpha),status,raw


def evaluate(rows,readers,prof,verify=False):
    results={}
    margins=defaultdict(list)
    for row in rows:
        reader=readers[row['key']]
        group='data' if row['bits'] else row['arm']
        views=variants(row,reader)
        for name,label,alpha,status,raw in predictions(row,reader,prof,views,verify):
            if name=='clean' and raw is not None and alpha=='0.01':
                margins[label].append(raw)
            cell=results.setdefault(label,{}).setdefault(alpha,{}).setdefault(group,{}).setdefault(name,Counter())
            cell[status]+=1
            cell['n']+=1
    for label,values in margins.items():
        delta=np.array(values)-margins['base']
        result=results[label]
        result['evidence']=dict(improved=int(np.sum(delta>1e-10)),median=float(np.median(delta)),
                                n=len(delta),true_tail=values)
        ref=results['base']['0.01']['data']
        data=result['0.01']['data']
        a=data['clean']['right']-ref['clean']['right']
        b=sum(data[f'p{n}']['right']-ref[f'p{n}']['right'] for n in (64,96,128))
        result['delta_clean']=a
        result['delta_prefix']=b
        result['gate']=a>=0 and (a>=2 or b>=5) and result['evidence']['improved']>len(delta)/2
        print(label,result['gate'],a,b,result['evidence']['improved'],round(float(np.median(delta)),3),
              [(k,d['right'],d['wrong'],d['n']) for k,d in data.items()],flush=True)
    return results


def run(root,tok,data,out):
    t0=time.process_time()
    tokenizer=load(tok)
    readers={k:ProsePayload(tokenizer,secret(k)) for k in KEYS}
    trainset=[r for f in ('ar','fast') for r in inputs(root,f)]
    counts=train(trainset,readers)
    prof=profiles(counts)
    print('training',counts.sum(axis=1).tolist(),flush=True)
    _,_,large,sha=check_large(tok,data,root/'qwen7-prose-v1/qwen7')
    rows=[r for r in large.values() if r['arm']!='clockmark']
    if len(rows)!=48:
        raise ValueError('incomplete evaluation set')
    results=evaluate(rows,readers,prof,verify=True)
    report=dict(counts=counts.tolist(),tables=prof,digests=sha,
                train_inputs={m:sha256((root/'r2s-prose-v1/r2s'/f'{m}.jsonl').read_bytes()).hexdigest()
                              for m in ('ar','fast')},
                results=results,gate=results['by_word']['gate'],cpu_seconds=time.process_time()-t0)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','tok','data','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
