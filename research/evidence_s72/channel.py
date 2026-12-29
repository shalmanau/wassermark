"""Key-independent ranks, one guaranteed neighborhood, one finite codebook.

Only the reference book builder uses randomness. The witness scores can be
arbitrarily dependent and need not be probabilities. Books are NOT encryption.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb
from random import Random

N,R,M=40,6,17
TITLE=720
RULES=("exact","hard","soft","reserve")
LEVELS=(100,1000)


@lru_cache(maxsize=32)
def base(n=N,r=R,m=M):
    if not 3<=r<=n-3 or not 1<=m<=comb(n,r):
        raise ValueError("Invalid book shape")
    rng=Random(TITLE)
    groups=[]
    for _ in range(10_000):
        plan=frozenset(rng.sample(range(n),r))
        if all(len(other-plan)>2 for other in groups):
            groups.append(plan)
            if len(groups)==m:
                return tuple(groups)
    raise ValueError("No packing found in budget")


def permute(order,r=R,m=M):
    if sorted(order)!=list(range(len(order))):
        raise ValueError("Bad permutation")
    return tuple(frozenset(order[j] for j in word) for word in base(len(order),r,m))


def book(seed,n=N,r=R,m=M):
    order=list(range(n))
    Random(seed).shuffle(order)
    return permute(order,r,m)


def neighborhoods(w,n):
    yield w
    for i in sorted(w):
        for j in range(n):
            if j not in w:
                yield (w-{i})|{j}


def weight(row,scores):
    return sum(scores[i] for i in row)


def tails(scores,r):
    """Integer suffix counts for sums of all r-subsets, incl. ties."""
    if not 1<=r<=len(scores) or any(type(x) is not int or not 0<=x<=256 for x in scores):
        raise ValueError("Integer scores in [0,256] required")
    maximum=max(scores)
    rows=[[0]*(i*maximum+1) for i in range(r+1)]
    rows[0][0]=1
    for k,x in enumerate(scores):
        for i in range(min(r,k+1),0,-1):
            target=rows[i]
            for j,count in enumerate(rows[i-1]):
                target[x+j]+=count
    out=rows[r]
    for j in reversed(range(len(out)-1)):
        out[j]+=out[j+1]
    if out[0]!=comb(len(scores),r):
        raise ArithmeticError
    return tuple(out)


@dataclass(frozen=True)
class Evidence:
    scores: tuple[int,...]
    r: int
    top: frozenset[int]
    volume: int
    protected: int
    tail: tuple[int,...]
    outside: tuple[int,...]

    @classmethod
    def build(cls,scores,r=R):
        scores=tuple(scores)
        tail=tails(scores,r)
        n=len(scores)
        top=frozenset(sorted(range(n),key=lambda j:(-scores[j],j))[:r])
        inside=[0]*len(tail)
        for plan in neighborhoods(top,n):
            inside[weight(plan,scores)]+=1
        for j in reversed(range(len(inside)-1)):
            inside[j]+=inside[j+1]
        outside=tuple(x-y for x,y in zip(tail,inside,strict=True))
        if min(outside)<0 or inside[0]!=1+r*(n-r):
            raise ArithmeticError
        return cls(scores,r,top,tail[0],inside[0],tail,outside)

    def cost(self,plan,method):
        """Number of public candidates with rank at least as good as this one."""
        if len(plan)!=self.r or not plan or min(plan)<0 or max(plan)>=len(self.scores):
            raise ValueError("Invalid fact set")
        if method=="exact":
            return 1 if self.top==plan else None
        if method=="soft":
            return self.tail[weight(plan,self.scores)]
        if method not in ("hard","reserve"):
            raise ValueError("Unknown estimator")
        if len(self.top-plan)<=1:
            return self.protected
        if method=="hard":
            return None
        return self.protected+self.outside[weight(plan,self.scores)]

    def size(self,m,factor,method):
        """Exact shortlist size before seeing a key, with public cutoff 1/factor."""
        if min(m,factor)<1:
            raise ValueError
        budget=self.volume//(m*factor)
        if method=="exact":
            return int(budget>=1)
        if method=="soft":
            return max((k for k in self.tail if k<=budget),default=0)
        if method not in ("hard","reserve"):
            raise ValueError("Unknown estimator")
        if self.protected>budget:
            return 0
        if method=="hard":
            return self.protected
        return self.protected+max((k for k in self.outside if k+self.protected<=budget),default=0)

    def decode(self,words,factor,method="reserve"):
        """Return the index, including zero for mark only, or abstain."""
        m=len(words)
        if min(m,factor)<1:
            raise ValueError
        budget=self.volume//(m*factor)
        choices=[]
        for i,w in enumerate(words):
            count=self.cost(w,method)
            if count is not None and count<=budget:
                if method=="reserve" and count==self.protected and len(self.top-w)<=1:
                    # At most one such word in any validated book.
                    return i
                choices.append(i)
        return choices[0] if len(choices)==1 else None
