"""Numerical check of S46-K before trace analysis. No models or writing keys."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .step import acceptance, proposals
from .joint_replay import beta
from wassermark.word_tracks import cutoffs


def numeric():
    rng=np.random.default_rng(465302)
    designs=[np.array(p) for p in ([.8,.2],[.6,.4],[.4,.4,.2],[1.-1.e-12,1.e-12],
                                    [.992,.006,.001],[.4,.2,.11,.08,.05,.01])]
    for n in (2,3,7,16,32,64):
        designs.append(np.ones(n)/n)
        for temp in (.08,.4,1.,2.,8.,25.,100.):
            p=np.exp(-np.sort(rng.random(n)*temp))
            designs.extend((p/p.sum(),p/p.sum()*.65))
    levels=np.asarray([float(beta(d)) for d in range(1,len(cutoffs(3))+1)])
    excess=balance=maxgain=0.
    count=0
    for p in designs:
        for i in range(0,len(levels),16):
            raw=proposals(p,levels[i:i+16])
            moved=raw*acceptance(raw)
            if raw.min()<0 or not np.isfinite(raw).all():
                raise ArithmeticError("invalid joint mass")
            excess=max(excess,float(np.max(raw.sum(-1)-p)))
            balance=max(balance,float(np.max(np.abs(moved-moved.swapaxes(1,2)))))
            maxgain=max(maxgain,float(np.max(np.triu(moved,1).sum(axis=(1,2)))))
            count+=len(raw)
    if excess>5e-14 or balance>5e-15:
        raise ArithmeticError("marginal mismatch")
    return dict(designs=len(designs),conditional_levels=count,largest_excess=excess,
                largest_imbalance=balance,best_unconditional_gain=maxgain)


def simulate(p,beta,rng,n=120000):
    p=np.asarray(p,dtype=float)
    q=np.r_[p,max(0.,1.-p.sum())]
    size=len(q)
    joint=proposals(p,[beta])[0]
    accepted=np.zeros((size,size))
    accepted[:-1,:-1]=acceptance(joint)
    before=np.zeros(size)
    after=np.zeros(size)
    passed0=np.zeros(size)
    passed=np.zeros(size)
    table=np.zeros((size,size))
    L=-np.log(beta)
    for start in range(0,n,4096):
        r=min(n-start,4096)
        clock=rng.exponential(size=(r,size))
        with np.errstate(divide='ignore'):
            winner=(clock/q).argmin(axis=1)
        green=clock<L
        green[:,-1]=False
        cand=np.where(green.any(axis=1),green.argmax(axis=1),winner)
        np.add.at(table,(winner,cand),1.)
        accepted_i=accepted[winner,cand]
        choice=np.where(rng.random(r)<accepted_i,cand,winner)
        t=np.arange(r)
        for ids,vals,success in ((winner,before,passed0),(choice,after,passed)):
            np.add.at(vals,ids,1.)
            np.add.at(success,ids[green[t,ids]],1.)
    table=table[:-1,:-1]/n
    np.fill_diagonal(table,0.)
    hit=-np.expm1(np.log(beta)/p)*p
    gain=np.triu(joint*accepted[:-1,:-1],1).sum(axis=1)
    target=hit+gain
    discrepancy=float(np.max(np.abs(passed[:-1]/n-target)))
    if max(discrepancy,float(np.max(np.abs(after/n-q))),float(abs(table-joint).max()))>.012:
        raise ArithmeticError("unexpected simulation error")
    return dict(p=p.tolist(),beta=beta,n=n,expected_gain=float(gain.sum()),
                measured_gain=float((passed-passed0).sum()/n),
                projection_error=discrepancy,marginal_error=float(np.max(np.abs(after/n-q))),
                joint_error=float(abs(table-joint).max()))


def main():
    rng=np.random.default_rng(465307)
    data=numeric()
    data['runs']=[simulate(p,b,rng) for p in ([.8,.2],[.5,.5],[.4,.3,.05],
                  [.9999,.0001],np.sort(rng.dirichlet(np.ones(64)))[::-1]) for b in (.5,.90,.98)]
    path=Path(__file__).with_name("step_check.json")
    path.write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")
    print({k:v for k,v in data.items() if k!='runs'})
    print(data['runs'][0])


if __name__=="__main__":
    main()
