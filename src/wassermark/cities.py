"""S29: choose four real places for an explanation of daylight in two hemispheres.

Each codeword is a pair of northern and a pair of southern cities. Its message
is determined by any two entries, but at least three are required for evidence.
The reader cannot verify the claims surrounding the names.
"""
from dataclasses import dataclass,field
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
from math import comb,isqrt,inf,nextafter
from operator import index
from pathlib import Path
import re
import secrets
import numpy as np
from .entities import normalize

LANGS=("en","de","ru")
TABLES=((48,24,1,3),(460,140,256,29),(2800,660,65536,367))
OFFSETS=(0,72,672)
COUNT=sum(a+b for a,b,*_ in TABLES)
TOKENS=re.compile(r"[^\W\d_]+")


def _index(value):
    if isinstance(value,(bool,np.bool_)):
        raise ValueError("Boolean is not a city or payload")
    try:
        return index(value)
    except TypeError as e:
        raise ValueError("Expected integer") from e


@lru_cache(maxsize=1)
def vocabulary():
    data=json.loads(Path(__file__).with_suffix('.json').read_bytes())
    lookup={}
    if len(data)!=COUNT or len({r['id'] for r in data})!=COUNT:
        raise ValueError("Invalid number of places")
    for mode,(n,s,_,_) in enumerate(TABLES):
        start=OFFSETS[mode]
        for j in range(start,start+n+s):
            record=data[j]
            if not 5<=abs(record['lat'])<=64 or (record['lat']>0)!=(j-start<n):
                raise ValueError("Invalid latitude or hemisphere")
            for form in (*record['names'],*record['alt']):
                key=normalize(form)
                if not TOKENS.fullmatch(key) or lookup.setdefault(key,j)!=j:
                    raise ValueError("Unusable or ambiguous city alias")
    return data,lookup


def extract(text):
    if not isinstance(text,str):
        raise TypeError("Expected plain text")
    lookup=vocabulary()[1]
    return frozenset(lookup[s] for s in TOKENS.findall(normalize(text)) if s in lookup)


def render(cities,lang="ru"):
    if lang not in LANGS:
        raise ValueError("Choose en, de or ru")
    data,_=vocabulary()
    a,b,c,d=(data[x]['names'][LANGS.index(lang)] for x in cities)
    if lang=='en':
        return (f"To see why day length changes with the seasons, compare {a} and {b} "
                f"with two places south of the equator, {c} and {d}. "
                "The first two are in the Northern Hemisphere, where a day in June has more hours "
                "of daylight than a day in December. In the other two, the pattern is reversed. "
                "Earth’s axis is tilted, so as the planet goes around the Sun, each hemisphere "
                "in turn spends more of each day in sunlight.")
    if lang=='de':
        return (f"Warum ändert sich die Tageslänge mit den Jahreszeiten? {a} und {b} liegen nördlich "
                "des Äquators. Dort ist es im Juni länger hell als im Dezember. "
                f"Für {c} und {d} auf der Südhalbkugel gilt das Gegenteil. "
                "Die Erdachse ist geneigt. Während die Erde um die Sonne kreist, ist mal die eine "
                "und mal die andere Halbkugel der Sonne zugeneigt.")
    return (f"Почему летом световой день длиннее? Сравним четыре города. {a} и {b} находятся "
            "к северу от экватора, поэтому в июне там светло дольше, чем в декабре. "
            f"{c} и {d} лежат южнее экватора, и там всё наоборот. "
            "Дело в наклоне земной оси. Когда полушарие наклонено к Солнцу, для наблюдателя "
            "в этом полушарии Солнце проводит больше времени над горизонтом.")


def mode_of(x):
    return int(x>=OFFSETS[1])+int(x>=OFFSETS[2])


@lru_cache(maxsize=96)
def price(mode,a,b):
    """Exact random-key mass, rounded upwards. No learned threshold."""
    n,s,m,_=TABLES[mode]
    if (a,b)==(2,2):
        volume=1+2*(n-2)+2*(s-2)
    elif a+b==3 and min(a,b)==1:
        volume=(n-1) if a==1 else (s-1)
    elif a+b==4 and min(a,b)==1:
        volume=3*((n-1) if a==1 else (s-1))
    elif a+b==5 and min(a,b)==2:
        volume=3
    else:
        return 0.
    return nextafter(float(Fraction(m*volume,comb(n,2)*comb(s,2))),inf)


def public(cities):
    """Group and price using no key-dependent information."""
    ids=frozenset(map(_index,cities))
    group=[set(),set(),set()]
    for x in ids:
        if not 0<=x<COUNT:
            raise ValueError("Unknown city ID")
        group[mode_of(x)].add(x)
    for mode,seen in enumerate(group):
        if 2*len(seen)<=len(ids) or not 3<=len(seen)<=5:
            continue
        a=sum(x<OFFSETS[mode]+TABLES[mode][0] for x in seen)
        cost=price(mode,a,len(seen)-a)
        if cost:
            return mode,frozenset(seen),cost
    return None


@dataclass(frozen=True)
class CityKey:
    order:tuple=field(repr=False)

    def __post_init__(self):
        seq=tuple(map(_index,self.order))
        if len(seq)!=COUNT:
            raise ValueError("Invalid key size")
        for mode,(n,s,_,_) in enumerate(TABLES):
            start=OFFSETS[mode]
            for a,b in ((start,start+n),(start+n,start+n+s)):
                if sorted(seq[a:b])!=list(range(a,b)):
                    raise ValueError("Positions must remain in their public city groups")
        object.__setattr__(self,"order",seq)

    @classmethod
    def _permuted(cls,shuffle):
        items=[]
        for n,s,_,_ in TABLES:
            for width in (n,s):
                start=len(items)
                items.extend(shuffle(range(start,start+width)))
        return cls(tuple(items))

    @classmethod
    def demo(cls,seed):
        gen=np.random.default_rng([634019,seed])
        return cls._permuted(gen.permutation)

    @classmethod
    def fresh(cls):
        gen=secrets.SystemRandom()
        return cls._permuted(lambda pool:gen.sample(pool,len(pool)))


def pair_to_slot(u,v):
    """Pairs 1<=u<v are ordered by v, then u."""
    return (v-1)*(v-2)//2+u-1


def slot_to_pair(slot):
    t=(1+isqrt(1+8*slot))//2
    return 1+slot-t*(t-1)//2,1+t


def positions(mode,slot):
    n,_,m,p=TABLES[mode]
    if not 0<=slot<m:
        raise ValueError("Invalid slot")
    u,v=slot_to_pair(slot)
    off=OFFSETS[mode]
    return off+(u+v)%p,off+p+(u*v)%p-1,off+n+u-1,off+n+v-1


@lru_cache(maxsize=3)
def _roots(p):
    return {i*i%p:i for i in range(1,(p+1)//2)}


def inverse_pair(mode,first,second):
    """Decode any pair from the four disjoint types, without scanning other messages."""
    n,_,m,p=TABLES[mode]
    off=OFFSETS[mode]
    a,b=first-off,second-off
    if a>b:
        a,b=b,a
    if a>=n:
        u,v=a-n+1,b-n+1
    elif b>=n:
        u=b-n+1
        if u>=p:
            return None
        if a<p:
            v=(a-u)%p
        elif a<2*p-1:
            v=(a-p+1)*pow(u,-1,p)%p
        else:
            return None
    elif a<p<=b<2*p-1:
        root=_roots(p).get((a*a-4*(b-p+1))%p)
        if root is None:
            return None
        u=(a-root)*((p+1)//2)%p
        v=(a+root)*((p+1)//2)%p
    else:
        return None
    if u>v:
        u,v=v,u
    if not 0<u<v<p:
        return None
    num=pair_to_slot(u,v)
    return num if num<m else None


@dataclass(frozen=True)
class CityResult:
    detected:bool
    bits:int
    value:int|None
    p:float
    reason:str
    observed:int
    matched:int=0


class CityReader:
    def __init__(self,key):
        if not isinstance(key,CityKey):
            raise ValueError("Use CityKey")
        self.key=key
        inverse=[0]*COUNT
        for index_,x in enumerate(key.order):
            inverse[x]=index_
        self.inverse=tuple(inverse)

    def encode(self,bits=0,value=None):
        bits=_index(bits)
        if bits not in (0,8,16) or (bits==0)!=(value is None):
            raise ValueError("Choose presence, 8 bits or 16 bits")
        slot=0 if value is None else _index(value)
        return tuple(self.key.order[t] for t in positions(bits//8,slot))

    def write(self,bits=0,value=None,*,lang="ru"):
        return render(self.encode(bits,value),lang=lang)

    def read(self,cities,*,alpha=.001):
        if not 0<alpha<1:
            raise ValueError("Invalid level")
        seen=frozenset(cities)
        req=public(seen)
        if req is None or req[2]>alpha:
            return CityResult(False,0,None,1.,"insufficient",len(seen))
        mode,ids,cost=req
        positions_seen={self.inverse[x] for x in ids}
        tried=set()
        for a,b in combinations(positions_seen,2):
            slot=inverse_pair(mode,a,b)
            if slot is None or slot in tried:
                continue
            tried.add(slot)
            overlap=sum(x in positions_seen for x in positions(mode,slot))
            if overlap>=max(3,len(ids)-1):
                return CityResult(True,8*mode,slot if mode else None,cost,"payload" if mode else "presence",
                                  len(seen),overlap)
        return CityResult(False,0,None,1.,"outside",len(seen))

    def detect(self,text,*,alpha=.001):
        return self.read(extract(text),alpha=alpha)
