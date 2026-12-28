"""Registered S14b replay, with both matched controls at the same stricter beta."""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np
from research.joint_payload.negative import ALPHAS,load
from research.local_reliability.negative import profiles
from research.local_reliability.score import event_data,truth
from research.qwen7.records import load as check_large
from research.walsh_clock.r2s import KEYS,secret
from wassermark.prose_payload import ProsePayload
from .core import labels,identifier,translate
from .sparse import evaluate,schedule,status
from .screen import SIM_SEEDS,views


def trial(r,reader,text,tables):
    b,v=r['bits'],r['payload']
    _,groups=event_data(reader,text)
    sample=groups[b]
    syms=truth(sample.signs,sample.labels,v)
    cells=reader.classes.histogram(text)
    code=identifier(b,v)
    for seed in SIM_SEEDS:
        mat=labels(cells,seed,r['key'])
        chosen=schedule(cells,seed,r['key'])
        for name,mask in [('none',chosen<0),('quarter',(chosen&3)==0),('half',(chosen&1)==0),
                          ('all',chosen>=0)]:
            # Masks are nested.
            mat[mask,4]=0
            origin=translate(syms,mat,code)
            d=evaluate(origin,mat,sample.kind,mask,tables)
            for a in ALPHAS:
                yield seed,name,str(a),status(d,b,v,a)


def run(root,tok,data,out):
    _,_,large,sha=check_large(tok,data,root/'qwen7-prose-v1/qwen7')
    rows=[r for r in large.values() if r['arm'] in ('local8','local16')]
    tokenizer=load(tok)
    readers={k:ProsePayload(tokenizer,secret(k)) for k in KEYS}
    prof=profiles()['by_word']
    results={}
    for i,r in enumerate(rows):
        if not i%6:
            print(i,flush=True)
        reader=readers[r['key']]
        for action,t in views(r,reader):
            if action not in ('clean','forced','p128'):
                continue
            for seed,method,alpha,x in trial(r,reader,t,prof):
                z=results.setdefault(alpha,{}).setdefault(method,{}).setdefault(action,Counter())
                z.update({'n':1,x:1,'found':int(x!='absent')})
    old=json.loads(Path(__file__).with_name('screen.json').read_bytes())['results']
    for a,d in results.items():
        for oldkey,newkey in [('0','none'),('1','all')]:
            for action,t in d[newkey].items():
                last=old[a][oldkey][action]
                if (last['found']!=t['found'] or (a=='0.001' and Counter(last)!=t)):
                    raise ArithmeticError('control mismatch')
        print(a,{k:[(t['found'],t['right'],t['wrong'])for t in s.values()] for k,s in d.items()})
    m=results['0.01']
    def diff(view,key):
        return (m['half'][view][key]-m['none'][view][key])/len(SIM_SEEDS)
    checks=dict(power=diff('clean','found')>=2 or diff('p128','found')>=4,
                clean=diff('clean','right')>=-2,prefix=diff('p128','right')>=-1,
                edited=diff('forced','right')>=-10,correct=all(m['half'][v]['wrong']==0
                                                              for v in ('clean','forced')))
    result=dict(inputs=sha,seeds=SIM_SEEDS,results=results,checks=checks,gate=all(checks.values()))
    print(result['checks'],result['gate'])
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','tok','data','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
