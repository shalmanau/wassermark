"""Predeclared H5c rates for held-out sets, with fixed and random key modes."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import ndtr

from wassermark.assignment import calibrated_pvalue, e_to_p
from wassermark.evaluation import (
    empirical_threshold, holm_adjust, mcnemar_exact, paired_delta, rank_auc, rate
)
from wassermark.semantic import inversion_pvalue
from wassermark.smooth import smooth_reference

from .batch import SKIP

ALPHAS=(.01,.001)
PRIMARY=(
    ('a','trans_delete','W_dp','W_diag',True),
    ('b','trans','W_dp','raw_rank',True),
    ('c','trans_delete','W_dp','raw_trend',False),
)


@lru_cache(maxsize=24)
def rank_cdf(m):
    return np.array([inversion_pvalue(m,i) for i in range(1+m*(m-1)//2)])


@lru_cache(maxsize=32)
def reference(m,n,profile):
    return smooth_reference(m,n,profile,draws=19999,seed=37001)


def rank_weight(scores,m,alpha):
    """Diagnostic expected positives if the boundary atom is randomized."""
    cdf=rank_cdf(m)
    i=np.searchsorted(cdf,alpha,side='right')
    previous=cdf[i-1] if i>0 else 0.
    frac=(alpha-previous)/(cdf[i]-previous)
    weight=(scores>-i).astype(float)+frac*(scores==-i)
    return weight


def null_p(name,scores,m,n):
    """Secondary checks. Order-only p-values require shuffled null inputs."""
    if name in ('U_linear6','R_linear6','U_step6','R_step6','left6','left3','H7_X'):
        return 'gaussian',ndtr(-scores)
    if name.endswith(('_trend','_diag','_linear')):
        return 'gaussian',ndtr(-scores)
    if name.endswith(('_refit','_rank')):
        valid=scores!=SKIP
        p=np.ones_like(scores,dtype=float)
        p[valid]=rank_cdf(m)[(-scores[valid]).astype(int)]
        # Ordinary rank tests need a shuffled input under a fixed key.
        return ('uniform_order' if name=='raw_rank' else 'gaussian'),p
    if name in ('W_dp','M_dp'):
        ref=reference(m,n,'iid' if name=='W_dp' else 'ma1')
        return 'gaussian_mc',calibrated_pvalue(scores,ref)
    if name in ('R_dp','W_cond','R_cond'):
        return 'markov',e_to_p(scores)
    raise ValueError(f'no reference law for {name}')


def metrics(decision,auc):
    n=len(decision)
    fp,tp=decision.sum(axis=0).tolist()
    a,b=rate(fp,n),rate(tp,n)
    return dict(fp=fp,tp=tp,fpr=a['estimate'],tpr=b['estimate'],
                fpr_lo=a['lo'],fpr_hi=a['hi'],fpr_upper_one_sided=a['upper_one_sided'],
                tpr_lo=b['lo'],tpr_hi=b['hi'],auroc=auc)


def summary_blocks(scores,lang,n,seed,*,secondary=True):
    """Yield summary rows for arrays with calibration examples *first*."""
    for scenario,methods in scores.items():
        m=n-n//4 if scenario.endswith('_delete') else n
        for name,x in methods.items():
            if x.ndim!=2 or x.shape[1]!=2 or not len(x) or len(x)%2 or not np.isfinite(x).all():
                raise ValueError('need two equal finite partitions with two classes')
            count=len(x)//2
            cal,test=x[:count,0],x[count:]
            auc=rank_auc(test[:,1],test[:,0])
            base=dict(lang=lang,n=n,seed=seed,scenario=scenario,method=name,
                      m=m,lists=count,skip_neg=int((test[:,0]==SKIP).sum()),
                      skip_pos=int((test[:,1]==SKIP).sum()))
            if secondary:
                mode,p=null_p(name,test,m,n)
            for alpha in ALPHAS:
                if 1/(len(cal)+1)<=alpha:
                    t=empirical_threshold(cal,alpha)
                    yield dict(**base,mode='cal',alpha=alpha,threshold_gt=t,
                               **metrics(test>t,auc),expected_fp=None,expected_tp=None)
                else:
                    yield dict(**base,mode='insufficient',alpha=alpha,threshold_gt=None,
                               **{k:None for k in ('fp','tp','fpr','tpr','fpr_lo','fpr_hi','fpr_upper_one_sided','tpr_lo','tpr_hi')},
                               auroc=auc,expected_fp=None,expected_tp=None)
                if secondary:
                    e_fp=e_tp=None
                    if name.endswith(('_rank','_refit')):
                        e_fp,e_tp=rank_weight(test,m,alpha).sum(axis=0).tolist()
                    yield dict(**base,mode=mode,alpha=alpha,threshold_gt=None,
                               **metrics(p<=alpha,auc),expected_fp=e_fp,expected_tp=e_tp)


def decisions(x,alpha):
    n=len(x)//2
    if n*2!=len(x) or x.shape[1]!=2:
        raise ValueError('need two equal partitions of pairs')
    t=empirical_threshold(x[:n,0],alpha)
    return t,x[n:]>t


def contrast(a,b,alpha=.01,*,draws=5000,seed=40517):
    ta,da=decisions(a,alpha)
    tb,db=decisions(b,alpha)
    ids=np.arange(len(da))
    delta=paired_delta(da[:,1],db[:,1],ids,seed=seed,draws=draws)
    fpr_delta=float(da[:,0].mean()-db[:,0].mean())
    return dict(threshold_a=ta,threshold_b=tb,alpha=alpha,
                test_n=len(ids),fpr_delta=fpr_delta,
                a=metrics(da,rank_auc(a[len(ids):,1],a[len(ids):,0])),
                b=metrics(db,rank_auc(b[len(ids):,1],b[len(ids):,0])),
                tpr_difference=delta,mcnemar=mcnemar_exact(da[:,1],db[:,1],ids))


def confirm(scores,*,draws=5000):
    """Primary EN -> RU, n=12, key 2027, nominal 1%. No adaptive switching."""
    rows=[]
    for label,scenario,a,b,mandatory in PRIMARY:
        methods=scores[scenario]
        r=contrast(methods[a],methods[b],draws=draws)
        rows.append(dict(label=label,scenario=scenario,first=a,second=b,mandatory=mandatory,**r))
    holm=holm_adjust([x['mcnemar']['p'] for x in rows])
    for row,p in zip(rows,holm,strict=True):
        delta=row['tpr_difference']
        row['holm_p']=float(p)
        row['meets_margin']=bool(delta['delta']>=.1-1.e-14 and delta['lo']>0 and
                                p<.05 and abs(row['fpr_delta'])<=.005+1.e-14)
    return dict(language='rus',seed=2027,n=12,alpha=.01,
                passed=all(r['meets_margin'] for r in rows if r['mandatory']),comparisons=rows)
