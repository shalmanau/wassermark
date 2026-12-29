"""S30e. Select from a proposal after a fixed eligibility filter.

Labels are integers 0..len(groups)-1. groups[x] identifies the group of label x.
Offers contain at most one label per group. Only the complete enumeration and
the independent flow check need SciPy/NumPy. The selector uses integers.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import math
from operator import index
import secrets


def elementary(values,r):
    """Integer elementary symmetric polynomial without enumeration."""
    if r<0:
        return 0
    e=[1]+[0]*r
    for i,x in enumerate(values):
        for j in range(min(i+1,r),0,-1):
            e[j]+=e[j-1]*x
    return e[r]


def group_sizes(groups,valid):
    sizes=Counter(groups)
    usable=Counter(i for i,ok in zip(groups,valid,strict=True) if ok)
    if not groups or set(sizes)!=set(range(len(sizes))):
        raise ValueError("Nonempty consecutive groups required")
    return (tuple(sizes[i] for i in range(len(sizes))),
            tuple(usable[i] for i in range(len(sizes))))


class Selector:
    """Uniform conditional marginal on eligible labels. See BALANCE.md §1."""

    def __init__(self,groups,valid):
        self.groups=tuple(map(index,groups))
        self.valid=tuple(map(bool,valid))
        self.d,self.v=group_sizes(self.groups,self.valid)
        if max(self.d)-min(self.d)>1:
            raise ValueError("No universal guarantee when group sizes differ by more than one")
        self.k=sum(self.v)

    def weights(self,offer):
        """Return integer (label, weight) pairs on the nonempty intersection."""
        offer=tuple(map(index,offer))
        if not offer or any(x<0 or x>=len(self.groups) for x in offer):
            raise ValueError("Invalid proposal")
        if len(set(self.groups[x] for x in offer))!=len(offer):
            raise ValueError("The proposal repeats a group")
        active=tuple(x for x in offer if self.valid[x])
        b=len(active)
        if b<2:
            return tuple((x,1) for x in active)
        values=[b*self.d[self.groups[x]]-self.v[self.groups[x]] for x in active]
        base=self.k*(b-1)-sum(values)
        return tuple((x,base+b*y) for x,y in zip(active,values,strict=True))

    def choose(self,offer,*,rng=None):
        categorical=self.weights(offer)
        if not categorical:
            return None
        total=sum(w for _,w in categorical)
        z=secrets.randbelow(total) if rng is None else int(rng.integers(total))
        for x,w in categorical:
            z-=w
            if z<0:
                return x
        raise ArithmeticError("Invalid weights")


def buckets(d,v,r):
    """Count proposals grouped by the set of groups with an eligible label."""
    if not 1<=r<=len(d) or any(x<1 or not 0<=u<=x for x,u in zip(d,v,strict=True)):
        raise ValueError("Invalid group counts")
    good=tuple(i for i,s in enumerate(v) if s)
    dropped=tuple(q-s for q,s in zip(d,v,strict=True))
    for b in range(1,min(r,len(good))+1):
        for subset in combinations(good,b):
            weight=math.prod(v[i] for i in subset)*elementary(
                (n for j,n in enumerate(dropped) if j not in subset),r-b)
            if weight:
                yield subset,weight


def flow(d,v,r):
    """Independent Hall check via integer max-flow on the compressed graph.

    A row (subset, multiplicity, transfers) records assignments per eligible
    bucket in tuple order. None indicates that an equal marginal is impossible.
    The integer implementation targets the sizes in BALANCE_PLAN.md.
    """
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow

    blocks=tuple(buckets(d,v,r))
    k=sum(v)
    a=sum(w for _,w in blocks)
    if a==0:
        return ()
    if k*a>np.iinfo(np.int32).max:
        raise OverflowError("Scipy capacity limit exceeded")
    last=len(blocks)+len(d)+1
    edges=[]
    for j,(subset,weight) in enumerate(blocks,1):
        edges.append((0,j,k*weight))
        edges.extend((j,last-i-1,k*weight) for i in subset)
    edges.extend((last-i-1,last,a*c) for i,c in enumerate(v) if c)
    src,dst,cap=zip(*edges)
    graph=csr_matrix((cap,(src,dst)),shape=(last+1,last+1),dtype=np.int64)
    result=maximum_flow(graph,0,last)
    if result.flow_value!=k*a:
        return None
    distribution=[]
    marginals=[0]*len(d)
    f=result.flow.toarray()
    for j,(subset,w) in enumerate(blocks,1):
        assignments=tuple(int(f[j,last-i-1]) for i in subset)
        if min(assignments)<0 or sum(assignments)!=k*w:
            raise ArithmeticError("Invalid outgoing flow")
        for i,m in zip(subset,assignments,strict=True):
            marginals[i]+=m
        distribution.append((subset,w,assignments))
    if marginals!=[a*c for c in v]:
        raise ArithmeticError("Unbalanced flow")
    return tuple(distribution)
