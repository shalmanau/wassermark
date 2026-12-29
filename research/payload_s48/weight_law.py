"""Score thresholds and prospective one-word guarantees for local covariates."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np

from .code import HIGH, LAW, WIDTHS


class SumLaw:
    """Upper bound on P(X_n1 + 2 X_n2 >= t), for independent ordinary sums."""

    def __init__(self, base):
        self.base = base

    def tail(self, n1, n2, s):
        if not (0 <= n1 and 0 <= n2 and n1+n2<=512):
            raise ValueError("only 0 to 512 positions")
        if not n2:
            return self.base.tail(n1, s)
        if not n1:
            return self.base.tail(n2, (np.asarray(s)+1)//2)
        # Each rounded survival function defines a stochastically larger
        # distribution. The sole extra rounding is the differencing and dot.
        short, long = min(n1,n2), max(n1,n2)
        self.base._extend(long)
        mass = -np.diff(self.base._tail[short])
        table = self.base._tail[long]
        values = np.asarray(s)
        flat = values.ravel()
        result = np.empty(len(flat))
        x = np.arange(len(mass))
        if n2==short:
            x *= 2
        for start in range(0,len(flat),64):
            q = flat[start:start+64,None]-x
            if n2!=short:
                q = (q+1)//2
            np.clip(q,0,len(table)-1,out=q)
            prob = table[q]@mass
            guard = prob*(1.+2e-10)+1e-260
            result[start:start+64] = np.minimum(1.,guard)
        return result.reshape(values.shape)

    @lru_cache(maxsize=16384)
    def cuts(self, n1, n2, alpha):
        if alpha not in (.01,.001):
            raise ValueError("invalid family level")
        den = np.array([(300 if alpha==.01 else 3000)<<b for b in WIDTHS])
        lo = np.zeros(3,dtype=np.int64)
        hi = np.full(3,HIGH*(n1+2*n2)+1,dtype=np.int64)
        while np.any(lo+1 < hi):
            c = (lo+hi)//2
            good = self.tail(n1,n2,c)*den<=1.
            lo = np.where(good,lo,c)
            hi = np.where(good,c,hi)
        return tuple(hi)


MIX = SumLaw(LAW)


def counts(a):
    return int(np.count_nonzero(a==1)),int(np.count_nonzero(a==2))


def schedules(coeff, neighbor):
    """Group the hypothetical edited weight profiles, with the original first."""
    coeff = np.asarray(coeff)
    if not np.isin(coeff,(0,1,2)).all():
        raise ValueError("weights must belong to {0,1,2}")
    first = counts(coeff)
    bypair = defaultdict(list)
    for i, a in enumerate(coeff):
        b = int(coeff[i+1]) if neighbor and i+1<len(coeff) else -1
        bypair[int(a),b].append(i)
    for (a,b), idx in bypair.items():
        new = []
        for u,v in product((0,1,2), (0,1,2) if b>=0 else (-1,)):
            c = tuple(first[j-1]+int(u==j)+int(v==j)-int(a==j)-int(b==j) for j in (1,2))
            new.append((u,v,c))
        yield a,b,np.array(idx),new


def envelope(coeff, observed, alpha, *, neighbor=False, law=MIX):
    """Uniform necessary true threshold and a sufficient pre-edit rival ceiling.

    observed is repeat × position of the W values, not the symbols themselves.
    need[t,b] is the least raw true sum surviving every public coefficient change.
    cost[t,b,r] gives the smallest sufficient gap above original rival scores.
    """
    coeff = np.asarray(coeff)
    if observed.ndim!=2 or len(coeff)!=observed.shape[1]:
        raise ValueError("misaligned score vectors")
    n_draw = len(observed)
    k = np.asarray(law.cuts(*counts(coeff),alpha))
    required = np.tile(k,(n_draw,1))
    cost = np.tile(k[:,None]-k[None,:],(n_draw,1,1))
    for a,b,idx,cases in schedules(coeff,neighbor):
        old = a*observed[:,idx]
        nearby = observed[:,idx+1] if b>=0 else 0
        for u,v,c in cases:
            harm = np.max(old+(b-v)*nearby,axis=1)
            g = np.asarray(law.cuts(*c,alpha))
            required = np.maximum(required,harm[:,None]+g[None,:])
            harm += HIGH*(u+max(0,v-b))
            cost = np.maximum(cost,harm[:,None,None]+g[None,:,None]-g[None,None,:])
    return required,cost


def limits(coeff, observed, alpha, *, neighbor=False, law=MIX):
    coeff = np.asarray(coeff)
    required,cost = envelope(coeff,observed,alpha,neighbor=neighbor,law=law)
    total = observed@coeff
    c = counts(coeff)
    k = np.asarray(law.cuts(*c,alpha))
    out = {}
    for j,b in enumerate(WIDTHS):
        if not b:
            continue
        robust = (total>=required[:,j]) & (len(coeff)>=8)
        admitted = (total>=k[j]) & (len(coeff)>=8)
        clean_risk = np.zeros(len(total))
        risk = np.zeros(len(total))
        for r,v in enumerate(WIDTHS):
            rivals = (1<<v) - int(v==b)
            clean_risk[admitted] += rivals*law.tail(*c,total[admitted]+k[r]-k[j])
            risk[robust] += rivals*law.tail(*c,total[robust]-cost[robust,j,r])
        out[str(b)] = dict(clean_high=float(np.mean(admitted)),
                           clean_low=float(np.mean(admitted*np.maximum(0.,1.-clean_risk))),
                           robust_high=float(np.mean(robust)),
                           robust_low=float(np.mean(robust*np.maximum(0.,1.-risk))))
    return out
