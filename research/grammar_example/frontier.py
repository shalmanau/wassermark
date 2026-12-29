"""S30f. Exact, history-free score/repetition tradeoffs for grouped offers."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from statistics import mean

from .balance import elementary


def indices(mask):
    while mask:
        bit=mask&-mask
        yield bit.bit_length()-1
        mask^=bit


@lru_cache(maxsize=16384)
def residual_count(base,d,r,hist):
    sizes=[]
    for j in range(d+1):
        hist,count=divmod(hist,base)
        sizes.extend([j]*count)
    return elementary(sizes,r)


@dataclass(frozen=True)
class Projection:
    masses: tuple[F,...]
    slope: F
    merit: F
    collision: F


class Book:
    """One finite experiment, normalizing within the successful offers only."""

    def __init__(self,groups,scores,r=3,*,free=False):
        self.free=free
        self.r=r
        self.groups=tuple(groups)
        self.valid=sum(1<<j for j,s in enumerate(scores) if s is not None)
        self.s=tuple(int(s) if s is not None else 0 for s in scores)
        g=max(groups)+1
        if not (len(self.groups)==len(self.s) and 1<=r<=g and self.valid):
            raise ValueError("Invalid grouped problem")
        self.masks=tuple(sum(1<<i for i,h in enumerate(self.groups) if h==j) for j in range(g))
        if not all(self.masks):
            raise ValueError("Expected consecutive groups")
        sizes=[b.bit_count() for b in self.masks]
        inactive=[(b&~self.valid).bit_count() for b in self.masks]
        self.a=1 if free else elementary(sizes,r)-elementary(inactive,r)
        self.d=max(sizes)
        self.square=sum(self.s[i]**2 for i in indices(self.valid))

    def prefixes(self,mask):
        selected=value=0
        for i in sorted(indices(mask),key=self.s.__getitem__,reverse=True):
            selected|=1<<i
            value+=self.s[i]
            yield value,selected

    @lru_cache(maxsize=16384)
    def increments(self,used):
        """One optimal subset per residual histogram (FRONTIER.md §3)."""
        if self.free:
            return tuple((mask,mask.bit_count(),int(not used),value)
                         for value,mask in self.prefixes(self.valid&~used))
        base=len(self.masks)+1
        pow_base=tuple(base**j for j in range(self.d+1))
        states={0:(0,0)}
        sizes=[]
        for group in self.masks:
            remaining=group&~used
            d=remaining.bit_count()
            sizes.append(d)
            options=[(pow_base[d],0,0)]
            options.extend((pow_base[d-m.bit_count()],v,m)
                           for v,m in self.prefixes(remaining&self.valid))
            following={}
            for hist,(value,mask) in states.items():
                for offset,score,items in options:
                    key=hist+offset
                    total=value+score
                    if key not in following or following[key][0]<total:
                        following[key]=total,mask|items
            states=following
        initial=elementary(sizes,self.r)
        return tuple((mask,mask.bit_count(),initial-residual_count(base,self.d,self.r,hist),score)
                     for hist,(score,mask) in states.items() if mask)

    @lru_cache(maxsize=1024)
    def project(self,lam):
        """Projection of lam*s, exact for every nonnegative rational lam."""
        if lam<0 or not isinstance(lam,F):
            raise ValueError("Expected a nonnegative rational tilt")
        scale=self.a*lam.numerator
        unit=lam.denominator
        p=[F()]*len(self.s)
        slope=F(self.square)
        used=0
        while used!=self.valid:
            bsize=0
            for mask,n,mass,score in self.increments(used):
                top=unit*mass-scale*score
                if not bsize or (top*bsize,-n)<(best*n,-bsize):
                    best,bsize,chosen,levels=top,n,mask,score
            if not bsize:
                raise ArithmeticError("Missing feasible increment")
            price=F(best,self.a*unit*bsize)
            for i in indices(chosen):
                p[i]=price+lam*self.s[i]
            slope-=F(levels**2,bsize)
            used|=chosen
        if min(p)<0 or sum(p)!=1 or slope<0:
            raise ArithmeticError("Bad projection")
        return Projection(tuple(p),slope,sum(c*t for c,t in zip(p,self.s,strict=True)),
                          sum(c*c for c in p))


@dataclass(frozen=True)
class Solution:
    target: F
    lam: F
    points: tuple[Projection,...]

    @property
    def merit(self):
        return mean(p.merit for p in self.points)

    @property
    def collision(self):
        return mean(p.collision for p in self.points)


def optimize(books,goal):
    """Solve the common mean constraint via certified piecewise linear interpolation."""
    if not books or not isinstance(goal,F):
        raise ValueError("Expected at least one book and an exact target")

    def point(lam):
        return Solution(goal,lam,tuple(book.project(lam) for book in books))

    low,high=F(),F(2)
    if (left:=point(low)).merit>=goal:
        return left
    # Positive differences in integer merit are at least 1. At lam=2 any
    # available strictly higher merit beats a possible probability gap of 1.
    right=point(high)
    if right.merit==goal:
        return right
    if right.merit<goal:
        raise ValueError("The goal exceeds the maximum score")
    x=low
    for _ in range(128):
        record=point(x)
        delta=goal-record.merit
        if not delta:
            return record
        if delta>0:
            low=x
        else:
            high=x
        slope=mean(s.slope for s in record.points)
        candidate=x+delta/slope if slope else low
        x=candidate if low<candidate<high else (low+high)/2
    raise ArithmeticError("Failed to locate an exact linear segment")
