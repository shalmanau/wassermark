"""Cross-fit on old ratings, withholding every pair from the scored document."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path
import math
import sys
import re
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata

BASE=Path('research/meaning_permute')


def rows(work,large=False):
    if large:
        big={k:(a,b,c) for k,a,b,c in map(json.loads,(work/'large/scores.jsonl').read_text().splitlines())}
    for group,grades,source,t5,rank in [
            ('dev',('first',),'s90_dev.json','first_t5.json','dev_rank.json'),
            ('transfer',('transfer','remainder'),'fresh2pairs.json','fresh2t5.json','syntax/fresh2rank.json')]:
        ratings={r['id']:r for name in grades for r in json.loads((BASE/(name+'_grades.json')).read_bytes())}
        data=json.loads((work/'syntax'/source).read_bytes())
        ts=json.loads((work/'syntax'/t5).read_bytes())
        rs=json.loads((work/rank).read_bytes())
        for r in data:
            i=r['id']
            if i not in ratings:continue
            u,v=r['from'],r['to']
            g=ratings[i]
            assert g['text_sha256']==hashlib.sha256(v.encode()).hexdigest()
            a,b=ts[i]
            record=dict(doc=r['doc'],group=group,key=i,source=u,target=v,kind=r['kind'],cost=r['cost'],
                        score=rs[i],direct=b,reverse=a,ok=g['grammar'] and g['natural'] and g['meaning'],
                        same=g['meaning'],difference=b-a)
            if large:
                _,x,y=big[group+'/'+i]
                record.update(large=x-y)
            yield record


def features(source,target,kind,cost,score,direct,reverse,large=None):
    a,b=[re.findall(r'\w+|[^\s]',s.lower()) for s in (source,target)]
    n=min(len(a),len(b))
    different=[i for i in range(n) if a[i]!=b[i]]
    lo,hi=(different[0],different[-1]+1) if different else (0,n)
    size=math.log(1+len(different))
    width=math.log(1+hi-lo)
    edge=lo==0 or hi>=n-1
    roles=[int(kind.endswith('-'+name)) for name in ('adjacent','local','subject','object')]
    values=[
        max(-12,min(8,direct-reverse)),math.log(1+abs(direct-reverse)),
        math.log(1+max(0,-direct)),math.log(1+max(0,-reverse)),
        max(-12,min(5,score)),max(-6,min(0,score)),math.log(1+cost),
        int(kind.startswith('relaxed')),int('frame' in kind),*roles,
        int(edge),int(lo==0),int(hi>=n-1),int(',' in a[lo:hi]),size,width,
        math.log(1+n), (hi-lo)/(n or 1)]
    if large is not None:
        values.extend([max(-12,min(8,large)),math.log(1+abs(large))])
    return values


def auc(y,v):
    y=np.asarray(y,dtype=bool)
    n=int(y.sum())
    return float((rankdata(v)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def train(x,y,mu=4.):
    center=x.mean(0)
    scale=np.maximum(.25,x.std(0))
    x=np.c_[np.ones(len(x)),(x-center)/scale]
    def obj(w):
        s=x@w
        z=w.copy()
        z[0]=0
        return float(np.logaddexp(0,s).sum()-s@y+.5*mu*(z@z)),x.T@(expit(s)-y)+mu*z
    fit=minimize(obj,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True)
    if not fit.success:raise RuntimeError('fit failed')
    weights=fit.x[1:]/scale
    return fit.x[0]-center@weights,weights


def run(work,output):
    big=(work/'large/scores.jsonl').exists()
    table=list(rows(work,big))
    y=np.array([r['ok'] for r in table],dtype=int)
    names=['source','target','kind','cost','score','direct','reverse']
    docs=np.array([r['doc'] for r in table])
    def metrics(v):
        order=np.argsort(-v,kind='stable')
        return dict(auc=round(auc(y,v),6),top={k:dict(joint=int(y[order[:k]].sum()),
                        meaning=int(sum(table[j]['same'] for j in order[:k]))) for k in (20,50,100)})
    out=dict(n=len(table),ok=int(y.sum()),docs=len(set(docs)))
    for key in ('score','difference','large'):
        if key in table[0]:out[key]=metrics(np.array([r[key] for r in table]))
    for use in ((False,True) if big else (False,)):
        x=np.array([features(*(r[k] for k in names),large=r.get('large') if use else None) for r in table])
        held=np.zeros(len(y))
        for doc in sorted(set(docs)):
            test=docs==doc
            b,w=train(x[~test],y[~test])
            held[test]=expit(x[test]@w+b)
        key='ensemble_large' if use else 'ensemble'
        out[key]=metrics(held)
        out[key]['cutoffs']=[(c,int((held>=c).sum()),int(y[held>=c].sum())) for c in (.5,.65,.75,.80,.85,.9)]
        b,w=train(x,y)
        out[key]['params']=[float(b),*w.tolist()]
    output.write_text(json.dumps(out,indent=2)+'\n')
    for key,data in out.items():
        if isinstance(data,dict):print(key,data['auc'],data['top'][50],data.get('cutoffs',''))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
