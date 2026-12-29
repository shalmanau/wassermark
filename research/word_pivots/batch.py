"""Integer S50 tests evaluated across columns of independent keys."""
from __future__ import annotations

from functools import lru_cache
import math
import numpy as np

from wassermark.lexical_pivot import M, Table
from wassermark.word_tracks import cutoffs, tail
from wassermark.wordcode import MIN_WORDS

ALPHAS = (.01,.001)
RULES = ("clean","del","sub","ins","worst")


@lru_cache(maxsize=2048)
def thresholds(S,w):
    """Integer inverse thresholds for U^(S/w), keeping duplicate cutoffs."""
    if S<w or not 1<=w<=4:
        raise ValueError("invalid weight or group mass")
    if S==w:
        return np.asarray(cutoffs(3),dtype=np.int64)
    result = []
    for q in range(1,len(cutoffs(3))+1):
        right = ((1 << (3*q))-7**q)**w << (52*S)

        def enough(z):
            return (z**S << (3*q*w))>=right

        estimate = int(M*math.exp(math.log1p(-(.875**q))*w/S))
        while estimate and enough(estimate-1):
            estimate -= 1
        while estimate<M and not enough(estimate):
            estimate += 1
        if estimate>=M:
            break
        result.append(estimate)
    return np.array(result,dtype=np.int64)


def group_vector(features,lookup,weights):
    masses = []
    for e in features:
        if len(e[1])<=len(weights):
            masses.append((lookup(e),weights[len(e[1])-1]))
    S = sum(w for _,w in masses)
    if S==0:
        return 0
    return np.maximum.reduce([np.searchsorted(thresholds(S,w),x,side="right") for x,w in masses])


@lru_cache(maxsize=8192)
def required(n,alpha):
    """First integer sum that the production exact upper tail accepts."""
    lo,hi = 0,max(128,12*n)
    if n==0:
        return 1
    while tail(n,hi)>alpha:
        hi *= 2
    while hi>lo+1:
        mid = (hi+lo)//2
        if tail(n,mid)>alpha:
            lo = mid
        else:
            hi = mid
    return hi


class Matrix(Table):
    def score(self,fs):
        return group_vector(fs,self.lookup,self.weights)

    def evaluate(self,repeats):
        shape = (len(ALPHAS),len(RULES),repeats)
        m = len(self.terms)
        if m<MIN_WORDS:
            return np.zeros(shape,dtype=bool)
        bounds = {k:{self.n:self.s} for k in ("ins","del","sub")}
        for kind,(size,total),extra in self.changes():
            for used in range(extra+1):
                n = size+extra-used
                s = total-self.loss*used
                bound = bounds[kind]
                bound[n] = np.minimum(bound[n],s) if n in bound else s
        out = np.ones(shape,dtype=bool)
        for i,alpha in enumerate(ALPHAS):
            out[i,0] = self.s>=required(self.n,alpha)
            for k,kind in enumerate(("del","sub","ins"),1):
                for n,vector in bounds[kind].items():
                    out[i,k] &= vector>=required(n,alpha)
            if m==MIN_WORDS:
                out[i,1] = False
            out[i,-1] = out[i,:-1].all(0)
        return out
