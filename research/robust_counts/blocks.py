"""Enumerate every key table and every 4-step trajectory, then convolve blocks."""
from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import binom, poisson

B=4
PROFILES={'uniform':[.5]*4,'dominant':[.85]*4,'varying':[.95,.75,.25,.5]}
TAPES=np.array(list(product([0,1],repeat=2*B)),dtype=int).reshape(-1,2,B)
PATHS=np.array(list(product([0,1],repeat=B)),dtype=int)


def future(ps):
    pmf=np.ones(1)
    for p in ps:
        pmf=np.convolve(pmf,[1-p,p])
    return pmf


def plan(p,kind):
    rows=[]
    A=H=rho=0.
    for t,base in enumerate(p):
        current=[]
        for c in range(p.shape[1]):
            freq=p[t+1:,c]
            truth=future(freq)
            if kind=='exact':
                a=truth
            elif kind=='next':
                a=np.eye(1,len(truth))[0]
            elif kind=='poisson':
                a=poisson.pmf(np.arange(len(truth)),sum(freq))
            else:
                raise ValueError(kind)
            w=base[c]*(1-base[c])/len(p)
            A+=w*(a@a)
            H+=w*(a@truth)
            rho+=w*(truth@truth)
            current.append(a)
        rows.append(current)
    return rows,(float(A),float(H),float(rho))


def pair_variation(p):
    pmf=np.prod(p[np.arange(B),PATHS],axis=1)
    counts=PATHS.sum(1)
    diff=np.abs(counts[:,None]-counts)
    # For 2 classes the L1 distance divided by 2 is the first count gap.
    return float((pmf@diff@pmf)/B)


def shifts(p,a,gamma):
    fields=[]
    for t in range(B):
        recurrent=(PATHS[:,:t,None]==np.arange(2)).sum(1)
        pair=[]
        for c in range(2):
            q=TAPES[:,c,recurrent[:,c,None]+np.arange(B-t)]-gamma
            pair.append(q@a[t][c])
        fields.append(np.stack(pair,axis=-1))
    return np.stack(fields,axis=2)


def mean_increment(p):
    """Check optimal forecast against the difference of two full suffix sums."""
    exact,_=plan(p,'exact')
    worst=0.
    for t in range(B):
        for c in range(2):
            for prev in range(t+1):
                direct=np.zeros(len(TAPES))
                pref=np.pad(np.cumsum(TAPES[:,c],axis=1),((0,0),(1,0)))
                for path in product([0,1],repeat=B-t-1):
                    prob=math.prod(p[j,v] for j,v in enumerate(path,t+1))
                    k=prev+path.count(c)
                    direct+=prob*(pref[:,k+1]-pref[:,k])
                predicted=TAPES[:,c,prev:prev+B-t]@exact[t][c]
                worst=max(worst,float(abs(direct-predicted).max()))
    return worst


def distribution(p,gamma,h,lam):
    weights=lam*h
    w=p[None,None,:,:]*np.exp(weights-weights.max(axis=-1,keepdims=True))
    biased=w/w.sum(-1,keepdims=True)
    probability=np.take_along_axis(biased,PATHS[None,:,:,None],axis=-1).squeeze(-1).prod(-1)
    assert np.allclose(probability.sum(1),1.,rtol=0.,atol=1.e-12)
    independent=np.prod(p[np.arange(B),PATHS],axis=1)
    ones=TAPES.sum((1,2))
    prior=gamma**ones*(1.-gamma)**(2*B-ones)
    joint=probability*prior[:,None]
    total_kl=float((joint*np.log(probability/independent[None,:])).sum())
    counts=(PATHS[:,:,None]==np.arange(2)).sum(1)
    score=np.zeros_like(joint,dtype=np.int64)
    for c in range(2):
        pref=np.pad(np.cumsum(TAPES[:,c],axis=1),((0,0),(1,0)))
        score+=pref[:,counts[:,c]]
    pmf=np.bincount(score.ravel(),weights=joint.ravel(),minlength=B+1)
    assert abs(pmf.sum()-1)<1.e-12
    return pmf,total_kl


def convolve(p,blocks):
    if blocks<1 or blocks & (blocks-1):
        raise ValueError('expected a power of two')
    for _ in range(blocks.bit_length()-1):
        p=np.convolve(p,p)
    assert abs(p.sum()-1.)<1.e-10
    return p


def check_law(p,kind,gamma,n,delta):
    a,(A,H,rho)=plan(p,kind)
    h=shifts(p,a,gamma)
    sigma=math.sqrt(gamma*(1.-gamma))
    eps=delta is None
    d=math.sqrt(2/A) if eps else delta
    pmf,kl=distribution(p,gamma,h,d/(sigma*math.sqrt(n)))
    full=convolve(pmf,n//B)
    z=(np.arange(n+1)-gamma*n)/(sigma*math.sqrt(n))
    mu=float(z@full)
    var=float((z-mu)**2@full)
    tpr={}
    for alpha in [.01,.001]:
        threshold=int(binom.isf(alpha,n,gamma))+1
        assert binom.sf(threshold-1,n,gamma)<=alpha<binom.sf(threshold-2,n,gamma)
        tpr[str(alpha)]=dict(threshold=threshold,null=float(binom.sf(threshold-1,n,gamma)),
                   exact=float(full[threshold:].sum()),predicted=float(ndtr(ndtri(alpha)+d*H)))
    return dict(predictor=kind,gamma=gamma,n=n,delta=d,equal_budget=eps,
                A=A,H=H,rho=rho,efficiency=H*H/(rho*A),mean=mu,
                expected_mean=d*H,variance=var,kl=kl*n/B,expected_kl=d*d*A/2,
                mass_error=float(abs(full.sum()-1.)),tpr=tpr)


def run(out):
    data={}
    for name,p0 in PROFILES.items():
        p=np.column_stack((p0,1.-np.array(p0)))
        rho=pair_variation(p)
        distance=abs(plan(p,'exact')[1][2]-rho)
        diff=mean_increment(p)
        assert distance<1.e-10 and diff<1.e-10
        rows=[check_law(p,k,g,n,d) for k,g,n,d in
          product(['exact','next','poisson'],[.2,.5],[64,256,1024,4096],[2.,4.,None])]
        data[name]=dict(pair_variation=rho,rho_discrepancy=distance,forecast_discrepancy=diff,rows=rows)
        small=[r for r in rows if r['n']==4096 and r['delta']==2.]
        errors=dict(mean=max(abs(r['mean']-r['expected_mean']) for r in small),
                    var=max(abs(r['variance']-1) for r in small),
                    kl=max(abs(r['kl']-r['expected_kl']) for r in small))
        print(name,rho,errors,flush=True)
        data[name]['passed']=max(errors.values())<=.1
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))
