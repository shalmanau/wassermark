"""Linear-memory exact shift probabilities, including the two M5 windows."""
from __future__ import annotations

import numpy as np

from research.prose_model.codec import OUTCOMES
from research.prose_model.priced import OFFSET

from .engine import M, Q, RAW, R, PROFILES, targets, shift


LETTERS = np.array([256*i+j for i in range(97,123) for j in range(97,123)])


def sort_circle(v,size):
    assert size <= 1<<28
    x = np.sort(np.asarray(v,dtype=np.int32))
    delta = np.empty_like(x)
    np.subtract(x[1:],x[:-1],out=delta[:-1])
    delta[-1] = int(x[0])+size-int(x[-1])
    return x,delta


def union_pair(x,delta,narrow,broad,size):
    """Count shifts for two different widths. Ranks must be sorted.
    Space is O(V + R/wide), without materializing either union of arcs.
    """
    small = narrow[1]-narrow[0]
    large = broad[1]-broad[0]
    if not 0 < small <= large <= size:
        raise ValueError("invalid widths")
    hole = np.flatnonzero(delta>large)
    if not len(hole):
        return size
    prefix = np.empty(len(x)+1,dtype=np.int32)
    prefix[0] = 0
    np.cumsum(np.minimum(delta,small),dtype=np.int32,out=prefix[1:])

    def integral(t):
        turns,d = np.divmod(t-int(x[0]),size)
        u = d+x[0]
        j = np.searchsorted(x,u,side="right")-1
        return turns*int(prefix[-1])+prefix[j]+np.minimum(small,u-x[j])

    # In v = -z-1 + broad[1] the larger arcs start exactly at x.
    # Measure the smaller arcs only over each uncovered interval.
    origin = x[hole].astype(np.int64)-(broad[1]-narrow[1])
    extra = integral(origin+delta[hole])-integral(origin+large)
    return int(np.minimum(delta,large).sum()+extra.sum())


def spectrum(v):
    x,d = sort_circle(v,R)
    sizes = {k:int(np.minimum(d,targets(k)[0][1]-targets(k)[0][0]).sum())
             for k in PROFILES if k!="wide"}
    sizes["wide"] = union_pair(x,d,*targets("wide"),R)
    sizes["wide_other"] = int(np.minimum(d,8).sum())
    return {"count":len(v),"distinct":int(np.count_nonzero(d)),"largest_gap":int(d.max()),
            "shifts":sizes}


def observed(v, seed):
    """All reachable numbers at one fixed shift. No key-dependent sampling."""
    z = shift(seed)
    hit = {k:np.zeros(M if k in ("one","tenth","agreed") else 65536,dtype=bool)
           for k in PROFILES}
    for lo in range(0,len(v),65536):
        h = (np.asarray(v[lo:lo+65536],dtype=np.int64)+z)%R
        for k,w in Q.items():
            n = h//w
            hit[k][n[n<len(hit[k])]] = True
        hit["agreed"][h*M//R] = True
        n = h//8-257
        hit["wide"][n[(n>=0)&(n<OUTCOMES-257)]] = True
        j = (h-OFFSET)//1024
        hit["wide"][LETTERS[j[(j>=0)&(j<M)]]] = True
    priority = int(hit["wide"][LETTERS].sum())
    return {"seed":seed, **{k:int(hit[k].sum()) for k in hit if k!="wide"},
            "wide_letters":priority,"wide_regular":int(hit["wide"].sum())-priority}


def expected_tests(v,width,size=R):
    """Exact expected number of tests, counting failure as all paths tested."""
    n = len(v)
    order = np.argsort(v)
    where = np.empty(n,dtype=np.int32)
    where[order] = np.arange(n)
    x = np.asarray(v)[order]
    left = np.arange(n,dtype=np.int32)-1
    right = (left+2)%n
    left[0] = n-1
    delta = np.diff(x,append=int(x[0])+size)
    covered = int(np.minimum(delta,width).sum())
    total,final = 0,covered
    for i in reversed(range(n)):
        j = int(where[i])
        if i:
            a,b = int(left[j]),int(right[j])
            old,new = int(delta[a]),int(delta[j])
            covered += min(width,old+new)-min(width,old)-min(width,new)
            delta[a] += delta[j]
            right[a],left[b] = b,a
        else:
            covered = 0
        total += size-covered
    return {"shifts":final, "trials_sum":total,
            "success_trials_sum":total-n*(size-final)}
