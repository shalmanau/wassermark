"""Stationary Poisson superposition and a separate conditional sampling check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import gammainc,gammaincc,betainc,ndtr,ndtri


def scores(n,j,cost,finished,next_total,first_normal,first_fisher):
    return {'C':gammainc(n,cost),'F':gammaincc(n,finished),'L':gammaincc(j,next_total),
            'F+L':gammaincc(n+j,finished+next_total),
            'Beta':betainc(n,j,cost/(cost+next_total)),
            'Z-first':ndtr(-first_normal/np.sqrt(j)),'F-first':gammaincc(j,first_fisher)}


def fisher(e):
    return -np.log(-np.expm1(-e))


def normal(e):
    return ndtri(np.clip(np.exp(-e),1.e-300,np.nextafter(1.,0.)))


def histogram_scores(completed,first,following):
    n=len(completed)
    j=len(following)
    if n==0 or j==0:
        return {k:1. for k in ('C','F','L','F+L','Beta','Z-first','F-first')}
    return scores(n,j,float(np.sum(completed)),float(np.sum(fisher(np.asarray(completed)))),
                  float(np.sum(following)),float(np.sum(normal(np.asarray(first)))),
                  float(np.sum(fisher(np.asarray(first)))))


def transition(n=100000):
    rng=np.random.default_rng(411)
    weights=np.array([.65,.30,.05])
    later=np.array([[.15,.5,.35],[.44,.50,.06],[.72,.1,.18]])
    initial=rng.exponential(size=(n,len(weights)))
    elapsed=(initial/weights).min(1)
    first=(initial/weights).argmin(1)
    refill=rng.exponential(size=n)
    stats={}
    for label,offset in [('subtract',elapsed),('reuse',np.zeros(n))]:
        r=initial-offset[:,None]*weights
        r[np.arange(n),first]=refill
        second=(r/later[first]).argmin(1)
        joint=np.bincount(first*3+second,minlength=9).reshape(3,3)/n
        err=max(np.abs(joint-weights[:,None]*later).max(),np.abs(joint.sum(1)-weights).max())
        stats[label]={'joint':joint.tolist(),'max_error':float(err)}
    return stats


def summarize(stats):
    return {f:{str(a):int((p<=a).sum()) for a in [.01,.001]} for f,p in stats.items()}


def stationary(vocab,n,rng,repeats=2048):
    # The superposed process has rate one, arrival labels iid uniform. An
    # individual clock is consumed at speed 1/V, including before its first win.
    winner=rng.integers(0,vocab,size=(n,repeats))
    elapsed=rng.exponential(size=(n,repeats)).cumsum(0)/vocab
    last=np.zeros((repeats,vocab))
    row=np.arange(repeats)
    clocks=np.empty((n,repeats))
    first=np.empty_like(clocks,dtype=bool)
    for i in range(n):
        pos=winner[i]
        prev=last[row,pos]
        clocks[i]=elapsed[i]-prev
        first[i]=prev==0
        last[row,pos]=elapsed[i]
    active=last>0
    count=active.sum(1)
    following=elapsed[-1,:,None]-last+rng.exponential(size=last.shape)
    def score(f,t):
        log=fisher(f)
        return summarize(scores(n,count,f.sum(0),log.sum(0),(t*active).sum(1),
                                (normal(f)*first).sum(0),(log*first).sum(0)))
    signal=score(clocks,following)
    null=score(rng.exponential(size=clocks.shape),rng.exponential(size=following.shape))
    return dict(vocabulary=vocab,n=n,trials=repeats,mean_seen=float(count.mean()),signal=signal,null=null)


def main(out):
    law=transition()
    print('max errors',*(round(v['max_error'],5) for v in law.values()))
    rng=np.random.default_rng(51107)
    results=[stationary(v,n,rng) for v in [8,64,256] for n in [64,512]]
    for r in results:
        print(r['vocabulary'],r['n'],{k:round(p['0.01']/r['trials'],3) for k,p in r['signal'].items()})
    out.write_text(json.dumps(dict(transition=law,stationary=results),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    main(**vars(p.parse_args()))
