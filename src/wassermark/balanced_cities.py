"""Experimental S31-F4 profile. Two cyclic shifts per hemisphere.

This profile replaces S29, not a fallback or a second test on the same text.
A proof of the conditional one-example risk is in research/geo_fuzzy/BALANCED.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

from . import cities as c


PROFILE="S31-F4.1"
# (modulus for the evenly spaced offsets, two public multipliers)
PARAMS=(None,(5,1,2),(199,1,5))


@dataclass(frozen=True)
class _Schedule:
    shifts: tuple[tuple[int,...],tuple[int,...]]
    difference: dict[int,int]
    direct: tuple[dict[int,int],dict[int,int]]
    wrapped: tuple[dict[int,int],dict[int,int]]


def _schedule(a,s,h,D,u,v):
    """Build O(h) tables for the six inverse cases, verifying all injections."""
    f,g=(tuple(a*(r*d%D)//D for d in range(h)) for r in (u,v))
    delta={(b-x)%a:d for d,(x,b) in enumerate(zip(f,g,strict=True))}
    direct=tuple({z:d for d,z in enumerate(shifts)} for shifts in (f,g))
    wrapped=tuple({(z-d+w)%a:d for d,z in enumerate(shifts) for w in (0,s)} for shifts in (f,g))
    if (s>a or h>s or len(delta)!=h or any(len(m)!=h for m in direct)
            or any(len(m)!=2*h for m in wrapped)):
        raise ValueError("Non-injective offset family")
    return _Schedule((f,g),delta,direct,wrapped)


@lru_cache(maxsize=2)
def schedule(mode):
    n,sz,m,_=c.TABLES[mode]
    if mode not in (1,2) or n%2 or sz%2:
        raise ValueError("Expected an even, non-marker table")
    a,s=n//2,sz//2
    return _schedule(a,s,(m+s-1)//s,*PARAMS[mode])


def positions(mode,slot):
    """Public position indices, always before random name permutations."""
    if mode==0:
        return c.positions(mode,slot)
    n,sz,m,_=c.TABLES[mode]
    if not 0<=slot<m:
        raise ValueError("Invalid slot")
    a,s=n//2,sz//2
    d,x=divmod(slot,s)
    f,g=schedule(mode).shifts
    start=c.OFFSETS[mode]
    return (start+(x+f[d])%a,start+a+(x+g[d])%a,
            start+n+x,start+n+s+(x+d)%s)


def inverse_pair(mode,first,second):
    """One bounded lookup, then validate the candidate against both indices."""
    n,sz,m,_=c.TABLES[mode]
    start=c.OFFSETS[mode]
    if first>second:
        first,second=second,first
    if not start<=first<second<start+n+sz:
        return None
    if mode==0:
        return c.inverse_pair(0,first,second)
    a,s=n//2,sz//2
    p,q=first-start,second-start
    table=schedule(mode)
    if p>=n:
        if p>=n+s or q<n+s:
            return None
        x=p-n
        d=(q-n-s-x)%s
    else:
        side,z=divmod(p,a)
        if q<n:
            if side!=0 or q<a:
                return None
            d=table.difference.get((q-a-z)%a)
            if d is None:
                return None
            x=(z-table.shifts[0][d])%a
        elif q<n+s:
            x=q-n
            d=table.direct[side].get((z-x)%a)
        else:
            y=q-n-s
            d=table.wrapped[side].get((z-y)%a)
            if d is None:
                return None
            x=(y-d)%s
    if d is None or x>=s or d*s+x>=m:
        return None
    slot=d*s+x
    quartet=positions(mode,slot)
    return slot if first in quartet and second in quartet else None


class BalancedReader:
    """Standalone S31-F4.1. Use a new CityKey and signal this profile explicitly.

    The class intentionally does not inherit CityReader. Older list decoders
    use the S29 arrangement and cannot be attached to a different codebook.
    """

    positions=staticmethod(positions)
    inverse_pair=staticmethod(inverse_pair)

    def __init__(self,key):
        base=c.CityReader(key)
        self.key=base.key
        self.inverse=base.inverse

    def encode(self,bits=0,value=None):
        bits=c._index(bits)
        if bits not in (0,8,16) or (bits==0)!=(value is None):
            raise ValueError("Choose presence, 8 bits or 16 bits")
        slot=0 if value is None else c._index(value)
        return tuple(self.key.order[t] for t in self.positions(bits//8,slot))

    def write(self,bits=0,value=None,*,lang="ru"):
        return c.render(self.encode(bits,value),lang=lang)

    def read(self,cities,*,alpha=.001):
        if not 0<alpha<1:
            raise ValueError("Invalid level")
        seen=frozenset(cities)
        req=c.public(seen)
        if req is None or req[2]>alpha:
            return c.CityResult(False,0,None,1.,"insufficient",len(seen))
        mode,ids,cost=req
        observed={self.inverse[x] for x in ids}
        done=set()
        for x,y in combinations(observed,2):
            slot=self.inverse_pair(mode,x,y)
            if slot is None or slot in done:
                continue
            done.add(slot)
            matched=sum(i in observed for i in self.positions(mode,slot))
            if matched>=max(3,len(ids)-1):
                return c.CityResult(True,8*mode,slot if mode else None,cost,"payload" if mode else "presence",
                                    len(seen),matched)
        return c.CityResult(False,0,None,1.,"outside",len(seen))

    def detect(self,text,*,alpha=.001):
        return self.read(c.extract(text),alpha=alpha)
