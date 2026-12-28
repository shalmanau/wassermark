"""Secondary conditional matching and optimal path controls on H5c prefixes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp

from wassermark.assignment import Plan, matching_logs, monotone_logs, slot_key
from wassermark.edges import edge_key, edge_scores, exact, path_z, reorder_scores
from .batch import SKIP,embed,gather,kendall,optimal,project
from .design import attacks,Attack,digest
from .heldout import load_scores,read,save_scores

N=12
SEED=2027
HALF=1200
METHODS=('W_cond','R_cond','H7_X','simple_refit')


def indices(total,half=HALF):
    if total%2 or total<2*half or half<1:
        raise ValueError('not enough lists for the agreed prefixes')
    i=np.arange(half)
    return np.r_[i,i+total//2]


def conditional_matrix(values,orders,plan=Plan()):
    """All partial matchings in the denominator ignore row permutations."""
    b,m,n=values.shape
    lengths,log_weights=plan.mixture(m,n)
    logits=plan.tau*values-.5*plan.tau**2
    log_all=np.stack([matching_logs(a)[lengths] for a in logits])
    offset=np.array([math.lgamma(int(l)+1) for l in lengths])+log_weights
    out=[]
    for order in orders:
        mono=monotone_logs(gather(logits,order))[...,lengths]
        out.append(logsumexp(mono-log_all+offset,axis=-1))
    return np.column_stack(out)


def evaluate_batch(x,y,plans,seed=SEED):
    b,n,d=x.shape
    if y.shape!=x.shape:
        raise ValueError('incompatible paired data')
    key=slot_key(seed,n,d)
    q=edge_key(seed,d)
    f=project(x,key)
    orders=embed(f)
    base=np.broadcast_to(np.arange(n),(b,n))
    in_edges=[edge_scores(a,q) for a in x]
    valid_path=np.array([s is not None for s in in_edges])
    orders['H7_X']=np.array([exact(s) if s is not None else base[i] for i,s in enumerate(in_edges)])
    cols,valid_simple=optimal(x@key.T)
    orders['simple']=cols.argsort(axis=1)
    for label,items,features in (('en',x,f),('trans',y,project(y,key))):
        for drop in (False,True):
            jobs={name:p for name,p in plans.items() if (name=='delete')==drop
                  and not (label=='trans' and name=='shuffle')}
            first=next(iter(jobs.values()))
            if drop:
                kept=base[first.keep].reshape(b,-1)
                a=gather(items,kept)
                data=project(a,key)
                inverse=first.keep.cumsum(axis=1)-1
            else:
                a,data,inverse=items,features,base
            if any(not np.array_equal(p.keep,first.keep) for p in jobs.values()):
                raise ValueError('can only pool orders with the same retained identities')
            simple,unique=optimal(a@key.T)
            edges=in_edges if label=='en' and not drop else [edge_scores(v,q) for v in a]
            pairs=[]
            for name,p in jobs.items():
                neg=gather(inverse,p.apply(base))
                pos={k:gather(inverse,p.apply(orders[k])) for k in ('W','R','H7_X','simple')}
                for ids in [neg,*pos.values()]:
                    if not (np.sort(ids,axis=1)==np.arange(a.shape[1])).all():
                        raise AssertionError('bad remaining order')
                pairs.append((neg,pos))
            conditional={}
            for method in ('W','R'):
                perms=[perm for neg,pos in pairs for perm in (neg,pos[method])]
                conditional[method]=conditional_matrix(data.slots[method],perms)
            for j,(name,(neg,pos)) in enumerate(zip(jobs,pairs,strict=True)):
                result={}
                for method in ('W','R'):
                    v=conditional[method][:,2*j:2*j+2].copy()
                    v[~data.valid[method]]=SKIP
                    v[~f.ok[method],1]=SKIP
                    result[method+'_cond']=v
                edge=np.full((b,2),SKIP)
                for i,s in enumerate(edges):
                    if s is not None:
                        edge[i,0]=path_z(reorder_scores(s,neg[i]))
                        if valid_path[i]:
                            edge[i,1]=path_z(reorder_scores(s,pos['H7_X'][i]))
                result['H7_X']=edge
                rank=np.column_stack([kendall(gather(simple,ids)) for ids in (neg,pos['simple'])]).astype(float)
                rank[~unique]=SKIP
                rank[~valid_simple,1]=SKIP
                result['simple_refit']=rank
                yield label if name=='none' else f'{label}_{name}',result


def evaluate(data,lang,*,n=N,seed=SEED,half=HALF,batch=32,progress=False):
    if batch<1 or len(data)%(2*n):
        raise ValueError('invalid split')
    total=len(data)//n
    idx=indices(total,half)
    rows=data.reshape(total,n,2,-1)[idx]
    plans=attacks(lang,n,total)
    result={}
    for i in range(0,len(idx),batch):
        region=slice(i,min(i+batch,len(idx)))
        ids=idx[region]
        group={k:Attack(p.keep[ids],p.positions[ids]) for k,p in plans.items()}
        for name,methods in evaluate_batch(rows[region,:,0],rows[region,:,1],group,seed):
            dst=result.setdefault(name,{})
            for k,vals in methods.items():
                if k not in dst:
                    dst[k]=np.full((len(idx),2),np.nan)
                dst[k][region]=vals
        if progress and (i//batch%5==0 or region.stop==len(idx)):
            print(lang,region.stop,'of',len(idx),flush=True)
    if any(not np.isfinite(a).all() for d in result.values() for a in d.values()):
        raise ArithmeticError('incomplete scores')
    return result


def run(cache,raw,lang,batch):
    data,checksum=read(cache,lang)
    path=raw/f'{lang}-{N}-{SEED}.npz'
    if path.exists() and set(load_scores(path)['en'])!=set(METHODS):
        raise ValueError('use separate cache for subset scores')
    start=time.perf_counter()
    scores=evaluate(data,lang,batch=batch,progress=True)
    total=len(data)//N
    save_scores(raw,lang,N,SEED,scores)
    record=dict(lang=lang,n=N,seed=SEED,full_lists=total,per_half=HALF,
                indices_sha256=digest(indices(total)),embeddings_sha256=checksum,
                seconds=time.perf_counter()-start)
    path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('raw',type=Path)
    p.add_argument('--languages',nargs='+',choices=['rus','qqp'],default=['rus','qqp'])
    p.add_argument('--batch',type=int,default=32)
    a=p.parse_args()
    for lang in a.languages:
        run(a.cache,a.raw,lang,a.batch)
