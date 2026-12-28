"""Exploratory paired recalibration diagnostic. See MULTI30K.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from wassermark.evaluation import empirical_threshold, mcnemar_exact
from .crosscheck import CAL, COUNT, SEEDS
from .heldout import load_scores

METHODS=('M_dp','simple','raw_rank','W_dp','W_diag')
PAIRS=((0,1),(0,2),(0,3),(3,4))


def rank_law(ncal,alpha):
    """Quantiles over fresh calibration draws for a continuous i.i.d. null."""
    k=int((ncal+1)*alpha)
    if not 0<k<=ncal:
        raise ValueError('unsupported alpha')
    return dict(k=k,quantiles=beta.ppf([.025,.5,.975],k,ncal+1-k).tolist())


def paired_bootstrap(cal,test,*,draws=5000,alpha=.01,seed=50671,batch=64):
    """Arrays [C,arms] and [T,arms,2]. Each draw uses the same IDs in all arms."""
    c,a=cal.shape
    n=len(test)
    if test.shape!=(n,a,2) or not np.isfinite(cal).all() or not np.isfinite(test).all():
        raise ValueError('expected finite aligned score arrays')
    if draws<1 or batch<1 or not n:
        raise ValueError('empty experiment')
    thresholds=np.array([empirical_threshold(x,alpha) for x in cal.T])
    k=int((c+1)*alpha)
    if not k or not np.array_equal(thresholds,np.partition(cal,-k,axis=0)[-k]):
        raise ValueError('threshold rank is ill-defined')
    original=test>thresholds[:,None]
    fixed=np.empty((draws,a,2))
    refit=np.empty_like(fixed)
    rng_c,rng_t=map(np.random.default_rng,np.random.SeedSequence(seed).spawn(2))
    # Row counts are sufficient. Take the k-th highest score with multiplicity.
    ranks=np.argsort(-cal,axis=0,kind='stable')
    # A short prefix covers the typical bootstrap tail. Fall back to the full
    # list if a replicate has unusually few observations in the prefix.
    prefix=min(c,max(k*3,40))
    sorted_test=np.transpose(test,(1,2,0)).argsort(axis=-1,kind='stable')
    for start in range(0,draws,batch):
        size=min(batch,draws-start)
        region=slice(start,start+size)
        ci=rng_c.integers(c,size=(size,c))
        ti=rng_t.integers(n,size=(size,n))
        offsets=np.arange(size)[:,None]
        counts=np.bincount((ci+c*offsets).ravel(),minlength=c*size).reshape(size,c)
        top=counts[:,ranks[:prefix]].cumsum(axis=1)
        if (top[:,-1]<k).any():
            top=counts[:,ranks].cumsum(axis=1)
        hits=np.argmax(top>=k,axis=1)
        cols=np.arange(a)
        new=cal[ranks[hits,cols],cols]
        weight=np.bincount((ti+n*offsets).ravel(),minlength=n*size).reshape(size,n)
        fixed[region]=(weight@original.reshape(n,-1)).reshape(size,a,2)/n
        for arm in range(a):
            for outcome in range(2):
                order=sorted_test[arm,outcome]
                above=np.searchsorted(test[order,arm,outcome],new[:,arm],side='right')
                before=np.c_[np.zeros(size),weight[:,order].cumsum(axis=1)]
                refit[region,arm,outcome]=1.-before[np.arange(size),above]/n
    return original,fixed,refit


def report(scores,*,draws=5000,seed=50671):
    values=np.stack([scores[key]['de_delete'][m] for key in SEEDS for m in METHODS],axis=1)
    if values.shape!=(COUNT,len(SEEDS)*len(METHODS),2):
        raise ValueError('wrong split or number of arms')
    original,fixed,refit=paired_bootstrap(values[:CAL,:,0],values[CAL:],draws=draws,seed=seed)
    def by_key(x):
        return x.reshape(len(x),len(SEEDS),len(METHODS),2).astype(float)
    obs,static,dynamic=map(by_key,(original,fixed,refit))
    results={}
    for i,j in PAIRS:
        record={}
        for index,label in enumerate([*SEEDS,'mean']):
            def effect(values):
                d=values[:,:,i]-values[:,:,j]
                return d.mean(axis=1) if label=='mean' else d[:,index]
            def ci(values):
                return np.quantile(effect(values),[.025,.5,.975],axis=0).T.tolist()
            entry=dict(effect=effect(obs).mean(axis=0).tolist(),
                       frozen=ci(static),recalibrated=ci(dynamic))
            if label!='mean':
                entry['mcnemar_tp']=mcnemar_exact(obs[:,index,i,1],obs[:,index,j,1],range(len(obs)))
            record[str(label)]=entry
        results[f'{METHODS[i]} - {METHODS[j]}']=record
    return dict(seed=seed,draws=draws,alpha=.01,cal=CAL,test=COUNT-CAL,scenario='de_delete',
                outcome_order=['FPR','TPR'],quantiles=[.025,.5,.975],
                calibration_law={str(a):rank_law(CAL,a) for a in (.01,.001)},comparisons=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    report_data=report({s:load_scores(args.raw/f'multi30k-12-{s}.npz') for s in SEEDS})
    args.output.write_text(json.dumps(report_data,indent=2,allow_nan=False)+'\n')
