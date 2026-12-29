"""Conditional beta-to-gamma calibration with a local edit envelope."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
from scipy.special import betainc, betaincc, gammaincinv, gammainccinv, gammaln

from research.conditional_pivot_s62.factor import whole, LOG_UNIT, SAFETY
from wassermark.lexical_pivot import M


# Deliberate downward clipping. For m<=33 it keeps the nonzero survival
# probabilities in the range of normal float64 values even for k=2.
X_MAX=1.-1.e-9


def stretch(k,m,x):
    """R(x)/x for the two CDFs in PLAN.md. Supports a batch of shapes."""
    k,m,x=np.broadcast_arrays(np.asarray(k),np.asarray(m),np.asarray(x,dtype=float))
    if np.any((k<1)|(m>33)|(k>=m)|(x<0.)|(x>1.)|~np.isfinite(x)):
        raise ValueError('bad beta-to-gamma arguments')
    x=np.minimum(x,X_MAX)
    a=k.astype(float,copy=False)
    b=m-k
    single=k==1
    zero=x<1.e-8
    out=np.empty_like(x)
    if zero.any():
        # Limit as x decreases to zero. A conservative underestimate for small x.
        h=a[zero]
        out[zero]=np.exp((gammaln(m[zero])-gammaln(b[zero]))/h)
    idx=single&~zero
    u=x[idx]
    out[idx]=-(m[idx]-1.)*np.log1p(-u)/u
    idx=~single&~zero
    if idx.any():
        u,v,w=a[idx],b[idx],x[idx]
        sf=betaincc(u,v,w)
        small=sf<.5
        result=np.empty_like(w)
        result[small]=gammainccinv(u[small],sf[small])
        if not np.all(small):
            other=~small
            cdf=betainc(u[other],v[other],w[other])
            result[other]=gammaincinv(u[other],cdf)
        out[idx]=result/w
    return out


def points(z):
    if not np.all(np.isfinite(z)):
        raise ValueError('nonfinite conditional output')
    return np.maximum(0,np.floor(z/LOG_UNIT-SAFETY)).astype(np.int32)


def one_leaf(z,m,total):
    """Each column is a table. z contains the observed cell lower endpoints."""
    k=len(z)
    if not k:
        return np.zeros_like(total,dtype=np.int32)
    scale=stretch(k,m,z.sum(axis=0)/total)/total
    return points(z*scale).sum(axis=0,dtype=np.int32)


def auxiliary(seed,n):
    """One public auxiliary table, not a feature usable by the model."""
    return np.random.default_rng([620512,seed]).integers(0,M,n,dtype=np.int64)


class Radial:
    def __init__(self,profile,raw,extra):
        self.profile=profile
        self.raw=whole(raw)
        extra=whole(extra)
        if self.raw.ndim!=2 or len(self.raw)!=len(profile.labels) or self.raw.shape[1]==0:
            raise ValueError("wrong array for frequent groups")
        self.size=self.raw.shape[1]
        if extra.shape!=(len(profile.size),self.size):
            raise ValueError("missing auxiliary columns")
        self.valid=((self.raw>0)&(self.raw<M-1)).all(0)&((extra>0)&(extra<M-1)).all(0)
        data=np.clip(self.raw,1,M-2)
        self.lo=-np.log1p(-data/M)
        upper=-np.log1p(-(data+1)/M)
        self.total=-np.log1p(-(np.clip(extra,1,M-2)+1)/M)
        np.add.at(self.total,profile.which,upper)
        # Pad towards +infinity against rounding in the sum of at most 33 terms.
        self.total*=1.+64.*np.finfo(float).eps
        self.cache={}

    def leaf_options(self,leaf,active):
        """Cost with zero, one or two new entries. Impossible choices give zero loss."""
        known=self.lo[list(active)]
        m=self.profile.size[leaf]
        total=self.total[leaf]
        base=one_leaf(known,m,total)
        free=self.profile.leaves[leaf]
        entries=self.lo[free[~np.isin(free,active)]]
        budget=min(2,len(entries))
        options=[base,base,base]
        if budget:
            light=np.partition(entries,budget-1,axis=0)[:budget]
            light.sort(axis=0)
            for i in range(1,budget+1):
                joined=np.concatenate((known,light[:i]),axis=0)
                options[i]=one_leaf(joined,m,total)
        return base,np.maximum(0,base-options[1]),np.maximum(0,base-options[2])

    def score(self,indices,extra=0):
        """Lower score for any set containing the known groups and <= extra new groups."""
        if extra not in (0,1,2):
            raise ValueError('invalid extra budget')
        visible=defaultdict(list)
        for i in indices:
            visible[self.profile.which[i]].append(i)
        total=np.zeros(self.size,dtype=np.int32)
        first=second=double=total
        for leaf,active in visible.items():
            tag=tuple(sorted(active))
            if tag not in self.cache:
                self.cache[tag]=self.leaf_options(leaf,tag)
            base,one,two=self.cache[tag]
            total=total+base
            if extra:
                second=np.maximum(second,np.minimum(first,one))
                first=np.maximum(first,one)
                double=np.maximum(double,two)
        if extra==1:
            total-=first
        if extra==2:
            total-=np.maximum(first+second,double)
        return total,True
