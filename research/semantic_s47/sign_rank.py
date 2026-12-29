"""Finite exact sign-rank detector and its feature-space worst-case radius."""
from __future__ import annotations

from functools import lru_cache
from itertools import product
import math
import numpy as np


@lru_cache(maxsize=32)
def signs(n: int):
    if not 1<=n<=14:
        raise ValueError("This routine explicitly enumerates up to 14 signs")
    return np.asarray(list(product((-1.,1.), repeat=n)))


@lru_cache(maxsize=32)
def weights(size: int):
    subset = np.asarray(list(product((0.,1.), repeat=size)))[1:]
    return (subset / subset.sum(axis=1,keepdims=True)).T


def margins(w, ranks, batch=8192):
    """k-th least nonempty subset mean for each k. w contains u_i*c_i."""
    w = np.asarray(w,float)
    n = w.shape[-1]
    if not ranks or min(ranks)<1 or max(ranks)>=2**n:
        raise ValueError("Rank outside nonempty subset range")
    if min(n,max(ranks))>14:
        raise ValueError("Small-rank implementation")
    size = min(n,max(ranks))
    indices = np.asarray(ranks)-1
    out = np.empty((int(np.prod(w.shape[:-1])),len(ranks)))
    flat = w.reshape(-1,n)
    for begin in range(0,len(flat),batch):
        tile = flat[begin:begin+batch]
        least = np.sort(tile,axis=-1)[:,:size]
        candidates = least @ weights(size)
        # Sorting short prefixes only suffices. Do not select only prefix subsets.
        candidates.partition(indices,axis=-1)
        out[begin:begin+len(tile)] = candidates[:,indices]
    return out.reshape(*w.shape[:-1],len(ranks))


def read(c, u, v: float):
    """Conservative randomized p for arbitrary final c, no list of choices."""
    c = np.asarray(c,float)
    u = np.asarray(u,float)
    if c.ndim!=1 or c.shape!=u.shape or not np.all(np.abs(u)==1) or not 0<v<1:
        raise ValueError("Use one sign and one scalar feature per position")
    observed = u*c
    # Competitors differ from u on a subset. Counting this way treats u itself exactly.
    n = c.size
    removed = (signs(n)+1.)*.5
    rank = int(np.count_nonzero(removed @ observed <= 0))
    return (rank-1+v)/(1<<n)


def rank_weights(n, alpha):
    target = float(alpha) * 2**n
    lo = math.floor(target)
    extra = target - lo
    return {i:p for i,p in [(lo,1-extra),(lo+1,extra)] if p and i>0}


def normalize(x):
    length = np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,length,out=np.zeros_like(x),where=length>1e-10)


def context_features(m, a, b):
    """m, a, b index full, early-minus-late and token-slope embeddings, in order."""
    other = m.sum(axis=-2,keepdims=True)-m
    topic = normalize(other)
    residual = normalize(topic - (topic*m).sum(axis=-1,keepdims=True)*m)
    return {"topic": (topic*a).sum(axis=-1),
            "slope": (topic*b).sum(axis=-1),
            "resid": (residual*a).sum(axis=-1)}
