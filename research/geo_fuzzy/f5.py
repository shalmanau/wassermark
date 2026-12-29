"""S31-F5. Public set pricing before and after the disclosure of a single quartet.

Standalone research profile, not compatible with S29, F4 or F4+ keys.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb,inf,nextafter
from typing import NamedTuple

from wassermark import cities as c,geo_fuzzy as f,balanced_cities as b
from . import exact


PROFILE="S31-F5.1"


def refine(rows):
    """Eliminate double deficits by swapping the second north role."""
    rows=list(rows)
    degrees=Counter(p for row in rows for p in row)
    occupied={z:set() for _,z,_,_ in rows}
    for x,z,u,v in rows:
        if not occupied[z].isdisjoint((x,u,v)):
            raise ValueError("Repeated input pair")
        occupied[z].update((x,u,v))
    swaps=[]
    for i,(x,z,u,v) in enumerate(rows):
        if degrees[x]==47 or degrees[z]==47:
            continue
        if degrees[u]!=199 or degrees[v]!=199:
            raise ValueError("Unexpected low-degree southern endpoint")
        for j,(a,t,p,q) in enumerate(rows):
            if (degrees[a],degrees[t],degrees[p],degrees[q])!=(47,47,199,199):
                continue
            if not occupied[t].isdisjoint((x,u,v)) or not occupied[z].isdisjoint((a,p,q)):
                continue
            occupied[t].difference_update((a,p,q))
            occupied[z].difference_update((x,u,v))
            occupied[t].update((x,u,v))
            occupied[z].update((a,p,q))
            rows[i],rows[j]=(x,t,u,v),(a,z,p,q)
            swaps.append((i,j))
            break
        else:
            raise ArithmeticError("No compatible high-degree edge")
    return tuple(rows),tuple(swaps)


@lru_cache(maxsize=3)
def code(mode):
    rows,links=exact.code(mode)
    if mode!=2:
        return rows,links,()
    rows,swaps=refine(rows)
    start=c.OFFSETS[mode]
    lookup=[[] for _ in links]
    for slot,points in enumerate(rows):
        for v in points:
            lookup[v-start].append(slot)
    if any(len(x)!=len(y) for x,y in zip(links,lookup,strict=True)):
        raise ArithmeticError("Position loads changed")
    return rows,tuple(map(tuple,lookup)),swaps


def positions(mode,slot):
    if not 0<=slot<c.TABLES[mode][2]:
        raise ValueError("Invalid slot")
    return code(mode)[0][slot]


def inverse_pair(mode,first,second):
    n,s,*_=c.TABLES[mode]
    start=c.OFFSETS[mode]
    if not (start<=first<start+n+s and start<=second<start+n+s and first!=second):
        return None
    rows,links,_=code(mode)
    if len(links[first-start])>len(links[second-start]):
        first,second=second,first
    return next((slot for slot in links[first-start] if second in rows[slot]),None)


class Cost(NamedTuple):
    ordinary: Fraction
    exposed: Fraction
    factors: tuple[Fraction,Fraction,Fraction]

    @property
    def joint(self):
        return max(self.ordinary,self.exposed)


def coefficients(n,s,rows,*,offset=0):
    """Assume rows form a public packing with no repeated pair."""
    m=len(rows)
    split=offset+n
    degree=Counter(x for row in rows for x in row)
    dn=max(v-1 for x,v in degree.items() if x<split)
    ds=max(v-1 for x,v in degree.items() if x>=split)
    d0=max(m-1-sum(degree[x]-1 for x in row) for row in rows)
    factors=Fraction(d0),Fraction(dn*(n-3),2),Fraction(ds*(s-3),2)
    return Cost(Fraction(m,comb(n,2)*comb(s,2)),
                max(factors)/(comb(n-2,2)*comb(s-2,2)),factors)


def unit_cost(mode,rows):
    n,s,m,_=c.TABLES[mode]
    if len(rows)!=m:
        raise ValueError("Wrong number of slots")
    return coefficients(n,s,rows,offset=c.OFFSETS[mode])


@lru_cache(maxsize=3)
def unit(mode):
    return unit_cost(mode,code(mode)[0])


@dataclass(frozen=True)
class Menu:
    mode: int
    votes: dict[int,int]
    tail: tuple[int,...]
    hits: int
    allocation: int
    exact: bool

    def volume(self,ids):
        weights=[self.votes.get(i,0) for i in ids]
        if sum(x>0 for x in weights)<self.hits:
            return 0
        # Exact branch: S29 already treats the whole error ball as one set.
        return self.tail[self.hits if self.exact else sum(weights)]

    def price(self,volume,joint):
        if not volume:
            return 1.
        n,s,m,_=c.TABLES[self.mode]
        rate=unit(self.mode).joint if joint else Fraction(m,comb(n,2)*comb(s,2))
        price=self.allocation*volume*rate
        return min(1.,nextafter(float(price),inf))


def menus(text):
    """All public choices, including the complete histogram and active widths."""
    known=c.extract(text)
    req=c.public(known)
    if req:
        j,ids,_=req
        modes=(j,)
        votes=dict.fromkeys(ids,1)
        hits=max(3,len(ids)-1)
    else:
        modes=f.widths(known)
        terms={t for t in c.TOKENS.findall(c.normalize(text)) if len(t)>=4}
        votes=f.pool(terms,"weighted")
        hits=3
    entries=[]
    for j in modes:
        north,south=f.candidate_groups(votes,j)
        n,s,*_=c.TABLES[j]
        tail=tuple(f.score_tail(n,s,list(north.values()),list(south.values())))
        entries.append(Menu(j,north|south,tail,hits,len(modes),bool(req)))
    return tuple(entries)


class Reader(b.BalancedReader):
    """Cost a text through just one public menu, then look up supported slots.

    read(ids) uses the inherited exact identifier rule. detect(text) implements
    the combined exact/weighted rule with dual calibration.
    """
    positions=staticmethod(positions)
    inverse_pair=staticmethod(inverse_pair)

    def candidates(self,menu):
        rows,links,_=code(menu.mode)
        seen=Counter()
        start=c.OFFSETS[menu.mode]
        for x in menu.votes:
            seen.update(links[self.inverse[x]-start])
        for slot,hits in seen.items():
            if hits>=menu.hits:
                volume=menu.volume(self.key.order[k] for k in rows[slot])
                yield menu,slot,hits,volume

    def detect(self,text,*,alpha=.001):
        return decide([hit for menu in menus(text) for hit in self.candidates(menu)],alpha)


def decide(candidates,alpha,*,joint=True):
    if alpha not in (.001,.01):
        raise ValueError("Use the prespecified .001 or .01 thresholds")
    answer=None
    for menu,slot,count,volume in candidates:
        price=menu.price(volume,joint)
        if price>alpha:
            continue
        if answer is not None:
            return c.CityResult(False,0,None,1.,"ambiguous",0)
        answer=c.CityResult(True,8*menu.mode,slot if menu.mode else None,price,
                            "exact" if menu.exact else "approximate",len(menu.votes),count)
    return answer or c.CityResult(False,0,None,1.,"outside",0)
