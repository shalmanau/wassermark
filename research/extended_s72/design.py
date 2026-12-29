"""Explore additive labels in cyclic and binary groups. No texts enter the search."""

from fractions import Fraction
import math
import random

import numpy as np

from .index import shell_counts, M, N


def vector_labels(dim, seed):
    """Grow a set with no repeated pair sum, using a fixed design seed."""
    rng = random.Random(seed)
    q = 1 << dim
    used = set()
    points = []
    for _ in range(N):
        for _try in range(500):
            x = rng.randrange(q)
            if x not in points and all((x^y) not in used for y in points):
                used.update(x^y for y in points)
                points.append(x)
                break
        else:
            return None
    return tuple(points)


def transform(seq):
    v = seq.copy()
    h = 1
    while h < len(v):
        t = v.reshape(-1,2,h)
        a,b = t[:,0].copy(), t[:,1]
        t[:,0] = a+b
        t[:,1] = a-b
        h *= 2
    return v


def krawtchouk():
    # Coefficients of (1+t)^(N-j) (1-t)^j
    t = N-2*np.arange(N+1)
    rows = [np.ones_like(t), t]
    for k in range(1, N):
        rows.append((t*rows[-1]-(N-k+1)*rows[-2])//(k+1))
    return np.array(rows)


K = krawtchouk()


def vector_counts(dim, labels):
    q = 1 << dim
    v = np.zeros(q, np.int64)
    v[list(labels)] = 1
    j = (N-transform(v))//2
    zero = (K@np.bincount(j, minlength=N+1))//q
    if zero[2] or zero[4]:
        raise ValueError("colliding pair")
    disjoint = [0]+[int(zero[2*u])*math.comb(2*u,u) for u in range(1,16)]
    minima = []
    for k in (11,15):
        counts = transform(K[k,j])//q
        assert int(counts.sum()) == math.comb(N,k)
        minima.append(int(counts.min()))
        assert int(counts @ (counts-1)) == pair_count(disjoint,k)
    return disjoint, minima


def pair_count(disjoint,k):
    return sum(math.comb(N-2*u,k-u)*disjoint[u] for u in range(3,k+1))


def available(k):
    return (math.comb(N,k)-1-k*(N-k)-math.comb(k,2)*math.comb(N-k,2))


def ratios(disjoint,k):
    total = pair_count(disjoint,k)
    return [Fraction(available(k)*math.comb(N-2*u,k-u)*disjoint[u],
                     total*math.comb(k,u)*math.comb(N-k,u)) for u in range(3,k+1)]


def candidates(max_seeds=32):
    yield (0,0),shell_counts(15)[1]
    for seed in range(72800,72800+max_seeds):
        for dim in (13,14,15):
            points = vector_labels(dim,seed)
            if not points:
                continue
            d,mins = vector_counts(dim,points)
            if min(mins)>=M:
                yield (dim,seed),d


def cyclic_labels(mod, seed):
    """Strong Sidon set, including diagonal sums (mod is odd)."""
    rng = random.Random(seed)
    sums, points = set(), []
    for _ in range(N):
        for _try in range(500):
            x = rng.randrange(mod)
            nxt = {(x+y)%mod for y in points}
            nxt.add((x+x)%mod)
            if x not in points and sums.isdisjoint(nxt):
                sums.update(nxt)
                points.append(x)
                break
        else:
            return None
    return tuple(points)


def cyclic_counts(mod, points):
    v=np.zeros((16,mod),dtype=np.int64)
    v[0,0]=1
    for i,x in enumerate(points):
        n=min(i+1,15)
        v[1:n+1]+=np.roll(v[:n],x,-1)
    d=[0]
    for j in range(1,16):
        total=int(v[j]@(v[j]-1))
        d.append(total-sum(math.comb(N-2*u,j-u)*d[u] for u in range(1,j)))
    assert not d[1] and not d[2]
    return d,[int(v[k].min()) for k in (11,15)]


def cyclic_pool(max_seeds=32, mod=32749, fifteen=False):
    for seed in range(72900,72900+max_seeds):
        p = cyclic_labels(mod,seed)
        if p is not None:
            d,mins=cyclic_counts(mod,p)
            if (mins[1] if fifteen else min(mins))>=M:
                yield (mod,seed),d


def optimize(pool, modes=(11,15)):
    from scipy.optimize import linprog
    both = []
    for item in pool:
        d=pool[item]
        both.append([1e6*float(x-1) for k in modes for x in ratios(d,k)])
    a=np.array(both).T
    m,n=a.shape
    result=linprog([0]*n+[1],A_ub=np.c_[a,-np.ones(m)], b_ub=np.zeros(m),
                   A_eq=np.array([[1]*n+[0]]),b_eq=[1],
                   bounds=[(0,None)]*n+[(None,None)],method="highs",
                   options={"threads":1})
    if not result.success:
        raise ValueError(result.message)
    w=result.x[:-1]
    print("basis",len(pool),"peak ppm",result.fun)
    for i,coef in enumerate(w):
        if coef>1e-8:
            print(list(pool)[i],coef)
    print("excess ppm",np.round(a@w,3))
    return w


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--cyclic"]:
        first=dict(cyclic_pool(96))
        both=dict(first)
        for mod in (34549,34829):
            first.update(cyclic_pool(96,mod=mod))
        optimize(first,(11,))
        both.update(cyclic_pool(36,mod=65521,fifteen=True))
        optimize(both,(15,))
    else:
        pool=dict(candidates(int(sys.argv[1]) if len(sys.argv)>1 else 32))
        optimize(pool)

