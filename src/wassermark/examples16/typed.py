"""S69b. Exactly one real match, equal numbers of both endpoint types."""

from fractions import Fraction
from functools import lru_cache
import math
import random

import numpy as np

from . import code as c


def orbit(values, g=c.G):
    # h0=empty, h1=left only, h2=right only, h3=both.
    j,r = c.shape(values)
    a = sum(x%2 for x in values)
    return g-j+r, a-r, j-a-r, r


def size(k, g=c.G):
    h=k//2
    return g * math.comb(g-1,k-2) * math.comb(k-2,h-1)


def legal(k, g=c.G):
    return g-k+1,k//2-1,k//2-1,1


def moves(h, remove):
    for state, mult in enumerate(h):
        if not mult:
            continue
        for bit in (1,2):
            if bool(state&bit)!=remove:
                continue
            h2=list(h)
            h2[state]-=1
            h2[state^bit]+=1
            yield state,bit,tuple(h2),mult


def overlap(k,h):
    """Exact source count at any observed four-state histogram."""
    j=h[1]+h[2]+2*h[3]
    target=legal(k,sum(h))
    if abs(j-k)>1:
        return 0
    if j!=k:
        return sum(mult for _,_,after,mult in moves(h,j>k) if after==target)
    count=int(h==target)
    for old,p,mid,n in moves(h,True):
        for new,q,after,m in moves(mid,False):
            if after==target:
                # The exact inverse at the same vertex would repeat h.
                count+=n*(m-(old^p==new and p==q))
    return count


@lru_cache(maxsize=256)
def price(h):
    g=sum(h)
    return sum((Fraction(m*overlap(k,h),size(k,g)) for k,m in c.SHORT.items()),Fraction())


def _next(state,opt):
    left,right,both,a,b=state
    return (left-(len(opt)==1 and opt[0]%2==1),
            right-(len(opt)==1 and opt[0]%2==0),
            both-(len(opt)==2),(a-sum(opt))%c.P,(b-sum(x*x for x in opt))%c.P)


def _start(k):
    return (k//2-1,k//2-1,1,*c.TARGET)


class Index:
    """Rank and unrank within one common pair of finite-field sums."""

    def __init__(self):
        # Even the sum of all states before partitioning by type fits uint64.
        assert max(2**j*math.comb(c.G,j)*c.G for j in range(7)) < 2**64
        self.table = np.zeros((c.G+1,4,4,2,c.P,c.P),np.uint64)
        self.table[c.G,0,0,0,0,0]=1
        for i in range(c.G-1,-1,-1):
            self.table[i]=self.table[i+1]
            for j,opt in enumerate(c.OPTIONS[i][1:]):
                to = [i]+[slice(None)]*3
                src = [i+1]+[slice(None)]*3
                to[j+1]=slice(1,None)
                src[j+1]=slice(None,-1)
                shift = sum(opt),sum(x*x for x in opt)%c.P
                self.table[tuple(to)]+=np.roll(self.table[tuple(src)],shift,(-2,-1))
        if any(self.total(k)<m for k,m in c.SHORT.items()):
            raise ValueError("insufficient ranks")

    def count(self,i,state):
        if min(state[:3])<0:
            return 0
        return int(self.table[(i,*state)])

    def total(self,k):
        return self.count(0,_start(k))

    def unrank(self,k,rank):
        if k not in c.SHORT or not 0<=rank<self.total(k):
            raise ValueError("unavailable rank")
        state = _start(k)
        values=set()
        for i,opts in enumerate(c.OPTIONS):
            for opt in opts:
                child=_next(state,opt)
                count=self.count(i+1,child)
                if rank<count:
                    state=child
                    values.update(opt)
                    break
                rank-=count
            else:
                raise AssertionError("incorrect DP")
        assert rank==0 and not any(state)
        return frozenset(values)

    def rank(self,values):
        k=len(values)
        if k not in c.SHORT or orbit(values)!=legal(k):
            raise ValueError("invalid shape")
        state=_start(k)
        rank=0
        for i,opts in enumerate(c.OPTIONS):
            actual=tuple(x for x in opts[-1] if x in values)
            for opt in opts:
                child=_next(state,opt)
                if opt==actual:
                    state=child
                    break
                rank+=self.count(i+1,child)
        if any(state):
            raise ValueError("invalid sums")
        return rank


class Book:
    def __init__(self,index,seed):
        self.index=index
        pairs=list(range(c.G))
        random.Random(seed).shuffle(pairs)
        self.forward=(0,*(2*i+s for i in pairs for s in (1,2)))
        self.inverse=[0]*(2*c.G+1)
        for i,v in enumerate(self.forward):
            self.inverse[v]=i

    def write(self,raw):
        return frozenset(self.forward[x] for x in self.index.unrank(*c.pack(raw)))

    def read(self,observed):
        values=frozenset(observed)
        if any(not 1<=x<=2*c.G for x in values):
            raise ValueError("unknown label")
        obs=frozenset(self.inverse[x] for x in values)
        matches=[]
        for k,m in c.SHORT.items():
            source=c.restore(obs,k)
            if source is not None and orbit(source)==legal(k):
                rank=self.index.rank(source)
                if rank<m:
                    matches.append(c.Read(c.unpack(k,rank),price(orbit(obs)),
                                         frozenset(self.forward[x] for x in source)))
        if len(matches)>1:
            raise AssertionError("overlapping neighbourhoods")
        return matches[0] if matches else None
