"""Read all R3 answers with fixed S11 tables and no knowledge of the correct arm."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import numpy as np

from research.grounded_prose.blind import records,ratings,check
from research.grounded_prose.evaluate import gate
from research.grounded_prose.generate import KEYS,MODELS,digest
from research.joint_payload.negative import ALPHAS,load
from research.paired_prose.evaluate import variants
from research.walsh_clock.r2s import secret
from wassermark.wordcode import words, MIN_WORDS
from wassermark.prose_payload import ProsePayload,select
from .score import event_data
from .negative import profiles


def sign_test(x):
    obs=abs(sum(x))
    null=[abs(sum(s*v for s,v in zip(signs,x,strict=True))) for signs in product([-1,1],repeat=len(x))]
    return sum(z>=obs-1.e-10 for z in null)/len(null)


def cells(reader,text,profiles_,b,v):
    if len(words(text))<MIN_WORDS:
        return {name:(reader.candidates(text),None) for name in profiles_}
    mark,info=event_data(reader,text)
    results={}
    for name,p in profiles_.items():
        candidates={0:mark}
        raw=None
        for w,e in info.items():
            candidates[w],s=e.decode(p,v if b==w else None)
            if s is not None:
                raw=s
        results[name]=(candidates,raw)
    return results


def assess(samples,grades,readers):
    frozen=profiles()
    results={}
    margins=defaultdict(list)
    ref_wrong=set()
    bad=set()
    for (model,arm,i),r in samples.items():
        if arm=='clockmark':
            continue
        reader=readers[r['key']]
        b,v=r['bits'],r['payload']
        role='data' if b else arm
        good=grades[model,arm,i].startswith('22')
        for action,t in variants(r['text'],reader.local):
            group=action.split('_')[0]
            tests=cells(reader,t,frozen,b,v)
            if action=='clean':
                initial=tests
            elif action=='typed':
                check(tests==initial,'retyping error')
            for name,(candidates,raw) in tests.items():
                if action=='clean' and b:
                    value=0. if raw is None else raw-tests['base'][1]
                    margins[name].append((i,value))
                for alpha in ALPHAS:
                    z=select(candidates,alpha=alpha)
                    status=('silent' if not z.detected else 'false' if arm=='plain' else
                            'right' if (b,v)==(z.bits,z.value) else 'wrong')
                    if (status=='wrong' and group in ('forced','clean') and
                            name in ('base','by_word')):
                        (ref_wrong if name=='base' else bad).add((model,arm,i,action,alpha))
                    counts={'n':1,status:1,'strict':int(good),'both':int(good and status=='right')}
                    if b:
                        c=candidates[b]
                        counts['raw']=int(c.guess==v and c.tied==1)
                    d=results.setdefault(name,{}).setdefault(str(alpha),{})
                    d.setdefault(role,{}).setdefault(group,Counter()).update(counts)
                    if name in ('base','by_word'):
                        d.setdefault(model+'-'+arm,{}).setdefault(group,Counter()).update(counts)
    for name,rows in margins.items():
        check(len(rows)==24,'missing marked outputs')
        v=[x[1] for x in rows]
        grouped=[sum(x for q,x in rows if q==j) for j in range(6)]
        results[name]['evidence']=dict(improved=sum(x>1.e-10 for x in v),median=float(np.median(v)),
                         sums=grouped,p=sign_test(grouped))
    def qualified(name):
        d=results[name]['0.01']
        eligible=[]
        for f in MODELS:
            for a in ('local8','local16'):
                t=d[f+'-'+a]
                n=d[f+'-plain']['clean']['strict']
                m={k:Counter(dict(z,strict_right=z['both'])) for k,z in t.items()}
                if gate(m['clean']['strict'],n,m['clean'],m['forced']):
                    eligible.append(f+'-'+a)
        return eligible
    base,new=results['base'],results['by_word']
    d=new['0.01']['data']['clean']['right']-base['0.01']['data']['clean']['right']
    conditions=dict(benefit=d>=2,margin=new['evidence']['median']>=.25,
                    no_new_wrong=not bad-ref_wrong,quality=bool(qualified('by_word')))
    return dict(results=results,gates=conditions,passed=all(conditions.values()),
                additional_wrong=sorted(bad-ref_wrong),qualified={n:qualified(n)for n in ('base','by_word')})


def run(tok,data,folder,grades,out):
    _,rows,sums,_=records(tok,data,folder)
    g=ratings(grades)
    check(set(g)==set(rows),'grades')
    tokenizer=load(tok)
    readers={k:ProsePayload(tokenizer,secret(k)) for k in KEYS}
    report=assess(rows,g,readers)
    report.update(inputs=sums,grades_sha256=digest(grades))
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name,o in report['results'].items():
        print(name,o['evidence']['improved'],round(o['evidence']['median'],3),o['evidence']['p'],
             [(o[a]['data'][k]['right'],o[a]['data'][k]['wrong'],o[a]['data'][k]['both'])
              for a in ('0.01','0.001') for k in ('clean','forced')])
    print(report['gates'],report['qualified'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('tok','data','folder','grades','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
