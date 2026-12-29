"""Public geometry of ordered fact aggregation. No source or candidate table at read time."""
from __future__ import annotations

from itertools import product
from math import sqrt
import numpy as np
from scipy.special import betaincinv, betainc


def centered(x):
    return x - np.mean(x,axis=-1,keepdims=True)


def norm(x):
    return np.sqrt((x*x).sum(axis=-1))


def unit(x):
    size = norm(x)[...,None]
    return np.divide(x,size,out=np.zeros_like(x),where=size>1e-12)


def critical(n,alpha=.01):
    """One-sided cap on the sphere of the n-1 dimensional subspace."""
    if n<3 or not 0<alpha<.5:
        raise ValueError("n >= 3, 0 < alpha < .5")
    return sqrt(1.-betaincinv((n-2)/2,.5,2.*alpha))


def pvalue(sizes,g):
    s = np.asarray(sizes,float)
    if s.ndim!=1 or len(s)<3 or np.any(s<=0) or not np.isfinite(s).all():
        return 1.
    v = centered(np.log(s))
    key = centered(np.asarray(g,float))
    if norm(v)<1e-12 or norm(key)<1e-12:
        return 1.
    score = float(np.clip(unit(v) @ unit(key),-1.,1.))
    tail = .5*betainc((len(v)-2)/2,.5,max(0.,1-score*score))
    return float(tail if score>=0 else 1.-tail)


def cuts(m,n,w=3):
    """All ordered decompositions of m atoms in n blocks, at most w per block."""
    def walk(left, blocks):
        if not blocks:
            if left==0:
                yield ()
            return
        for size in range(max(1,left-w*(blocks-1)),min(w,left-blocks+1)+1):
            for rest in walk(left-size,blocks-1):
                yield (size,)+rest
    rows = np.array(list(walk(m,n)),dtype=int)
    if not len(rows):
        return np.empty((0,n+1),int)
    return np.c_[np.zeros(len(rows),int),rows.cumsum(axis=1)]


def sums(lengths, groups):
    """Sum atom lengths only in a diagnostic simulation, not a writing algorithm."""
    totals = np.c_[np.zeros(len(lengths),int),np.cumsum(lengths,axis=-1)]
    return np.diff(totals[:,groups],axis=-1).transpose(1,0,2)


def options(pair):
    """All combinations of two approved translations in each slot without regrouping."""
    n = len(pair)
    variants = np.array(list(product(range(2),repeat=n)))
    return pair[np.arange(n),variants].transpose(0,2,1)


def signed_distance(z, sizes, tau):
    """True distance inside the cone; a signed support value outside."""
    perpendicular = np.sqrt(np.maximum(0.,sizes*sizes-z*z))
    return np.sqrt(1.-tau*tau)*z-tau*perpendicular


def certify(selected, keys, tau):
    """Sufficient for transfer for any log distortion up to the observed centered norm."""
    source = selected[:,0]
    distance = signed_distance((source*keys).sum(axis=1),norm(source),tau)
    error = norm(selected-source[:,None,:])
    return distance[:,None] > error


def evaluate_batch(z, keys, tau):
    """z has shape [trials, languages, sentences], keys [trials, sentences]."""
    score = (z*keys[:,None,:]).sum(axis=-1)
    sizes = norm(z)
    hit = (sizes>1e-12)&(score>=tau*sizes)
    certified = certify(z,keys,tau)
    if np.any(certified & ~hit):
        raise ArithmeticError("Unexpected certificate failure")
    return hit, certified
