"""One independent S31-F5mix profile. No decoder choice after a query."""
from __future__ import annotations

from collections import Counter
import random

from research.geo_fuzzy_opt import mixed
from wassermark import cities as c
from . import f5


PROFILE="S31-F5mix.1"


class MixedReader:
    """Example implementation. One table is drawn once, without the input text.

    The conditional theorem concerns one disclosure only. Reusing an instance
    on a stream does not give a collective guarantee.
    """
    def __init__(self,rng):
        n,s,*_=c.TABLES[0]
        marker=tuple(rng.sample(range(n),2)+rng.sample(range(n,n+s),2))
        self.rows=((marker,),tuple(mixed.sample(8,rng,soft=True)),tuple(mixed.sample(16,rng,soft=True)))
        links=[[] for _ in range(c.COUNT)]
        for mode,group in enumerate(self.rows):
            if len(group)!=c.TABLES[mode][2]:
                raise ValueError("Invalid group size")
            for slot,row in enumerate(group):
                for i in row:
                    if c.mode_of(i)!=mode:
                        raise ValueError("Invalid group assignment")
                    links[i].append(slot)
        self.links=tuple(map(tuple,links))

    @classmethod
    def demo(cls,seed):
        return cls(random.Random(seed))

    @classmethod
    def fresh(cls):
        return cls(random.SystemRandom())

    def encode(self,bits=0,value=None):
        bits=c._index(bits)
        if bits not in (0,8,16) or (bits==0)!=(value is None):
            raise ValueError("Choose presence, 8 bits or 16 bits")
        slot=0 if value is None else c._index(value)
        if not 0<=slot<len(self.rows[bits//8]):
            raise ValueError("Invalid slot")
        return self.rows[bits//8][slot]

    def write(self,bits=0,value=None,*,lang="ru"):
        return c.render(self.encode(bits,value),lang=lang)

    def supports(self,ids):
        seen=Counter()
        for i in ids:
            seen.update(self.links[i])
        return seen

    def read(self,ids,*,alpha=.001):
        """Exact-only control on sets of identifiers."""
        if alpha not in (.001,.01):
            raise ValueError("Choose .001 or .01")
        visible=frozenset(ids)
        req=c.public(visible)
        if req is not None:
            j,eligible,fee=req
            if fee<=alpha:
                for slot,hits in self.supports(eligible).items():
                    if hits>=max(3,len(eligible)-1):
                        return c.CityResult(True,j*8,slot if j else None,fee,"exact",len(visible),hits)
        return c.CityResult(False,0,None,1.,"outside",len(visible))

    def candidates(self,menu):
        for slot,hits in self.supports(menu.votes).items():
            if hits>=menu.hits:
                volume=menu.volume(self.rows[menu.mode][slot])
                yield menu,slot,hits,volume

    def detect(self,text,*,alpha=.001):
        # The F5mix one-disclosure per-set rate is already below the ordinary
        # independent-input coefficient. Use exactly the S31-F charge.
        candidates=[hit for menu in f5.menus(text) for hit in self.candidates(menu)]
        return f5.decide(candidates,alpha,joint=False)
