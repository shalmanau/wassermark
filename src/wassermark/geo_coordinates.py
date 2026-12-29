"""S31-C. Read public rounded coordinates, independently of place names.

This is a profile-specific reader. Do not retry multiple profiles with a key.
A point is a (latitude, longitude) pair in integer 1e-8 degrees.
"""
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from math import comb, inf, nextafter
from pathlib import Path
import re
import unicodedata

from . import cities as c

UNIT=10**8
GRID={"I":UNIT,"coarse":2*UNIT,"fine":UNIT//10}


def rounded(x,step):
    return ((abs(x)+step//2)//step)*step*(-1 if x<0 else 1)


def _degrees(x):
    y=Decimal(str(x))*UNIT
    if y!=int(y):
        raise ValueError("Unsupported coordinate precision")
    return int(y)


@lru_cache(maxsize=1)
def source():
    sidecar=json.loads(Path(__file__).with_suffix('.json').read_bytes())
    city_sha=hashlib.sha256(Path(c.__file__).with_suffix('.json').read_bytes()).hexdigest()
    if city_sha!=sidecar["cities_sha"]:
        raise ValueError("Mismatched city dictionary")
    return tuple((_degrees(p["lat"]),_degrees(lon))
                 for p,lon in zip(c.vocabulary()[0],sidecar["longitude"],strict=True))


@lru_cache(maxsize=4)
def grid(profile):
    """I and coarse are fixed grids. A increases honest precision only on collision."""
    if profile not in (*GRID,"A"):
        raise ValueError("Unknown grid")
    cities=c.vocabulary()[0]
    points=[None]*len(cities)
    order=sorted(range(len(cities)),key=lambda i:(-cities[i]["pop"],cities[i]["id"]))
    taken=set()
    for step in (tuple(10**j for j in range(8,-1,-1)) if profile=="A" else (GRID[profile],)):
        for idx in order:
            if points[idx] is not None:
                continue
            pair=tuple(rounded(q,step) for q in source()[idx])
            if profile!="A" or pair not in taken:
                points[idx]=pair
                taken.add(pair)
    if None in points:
        raise ValueError("Could not separate public locations")
    buckets=[defaultdict(list) for _ in c.TABLES]
    for idx,point in enumerate(points):
        buckets[c.mode_of(idx)][point].append(idx)
    return tuple(points),tuple({p:tuple(ids) for p,ids in d.items()} for d in buckets)


def _fmt(value):
    return format(Decimal(abs(value))/UNIT,'f')


def render(ids,profile="I"):
    points,_=grid(profile)
    def term(idx):
        lat,lon=points[idx]
        return (f"{c.vocabulary()[0][idx]['names'][0]} "
                f"({_fmt(lat)}° {'N' if lat>0 else 'S'}, {_fmt(lon)}° {'E' if lon>=0 else 'W'})")
    a,b,u,v=(term(x) for x in ids)
    return (f"To explore how day length changes with the seasons, find four places on a map "
            f"using their approximate coordinates. Compare {a} and {b} with {u} and {v}. "
            "In the first two places, north of the equator, there are more hours of daylight "
            "in June than in December. In the other two, south of the equator, the pattern is reversed. "
            "As Earth orbits the Sun, its tilted axis makes each hemisphere lean toward "
            "the Sun in turn, giving that hemisphere longer days.")


_NUMBER=r"([0-9]{1,3}(?:[.,][0-9]{1,8})?)"
_UNIT=r"(?:\s*(?:°|º|deg(?:ree)?s?\.?|градус(?:а|ов)?))?\s*"
_LAT=r"(north(?:ern)?(?:\s+latitude)?|south(?:ern)?(?:\s+latitude)?|[ns]|(?:северной|южной)\s+широты|[сю]\s*\.?\s*ш\.?|[сю])"
_LON=r"(east(?:ern)?(?:\s+longitude)?|west(?:ern)?(?:\s+longitude)?|[ew]|(?:восточной|западной)\s+долготы|[вз]\s*\.?\s*д\.?|[вз])"
_PAIR=re.compile(r"(?<![0-9.,])"+_NUMBER+_UNIT+_LAT+r"[\s.,;/]+"
                 +_NUMBER+_UNIT+_LON+r"(?![^\W\d_])")


def extract(text):
    """Suffix notation in English and Russian. Never use words naming cities."""
    clean=unicodedata.normalize("NFKC",text).casefold()
    out=[]
    for a,h,b,d in _PAIR.findall(clean):
        lat,lon=(_degrees(n.replace(',','.')) for n in (a,b))
        if lat<=90*UNIT and lon<=180*UNIT:
            out.append((lat if h[0] in "nс" else -lat,lon if d[0] in "eв" else -lon))
    return tuple(out)


def pair_counts(n,groups):
    """Number of unordered pairs matching exactly 0,1,2 coordinate slots."""
    # groups is (number of eligible cities in a cell, multiplicity in text).
    occupied=sum(m for m,_ in groups)
    none=comb(n-occupied,2)
    both=comb(occupied,2)-sum(comb(m,2) for m,r in groups if r==1)
    return none,comb(n,2)-none-both,both


def volumes(mode,tally,buckets):
    n,s,_,_=c.TABLES[mode]
    q=[[],[]]
    for point,r in tally.items():
        ids=buckets.get(point)
        if ids:
            q[int(point[0]<0)].append((len(ids),r))
    _,a,b=pair_counts(n,q[0])
    _,u,v=pair_counts(s,q[1])
    return b*v, b*v+b*u+a*v


def plan(points,profile="I",alpha=.001,*,exact=False):
    """Pre-key budget over all widths, with abstention on unaffordable shapes."""
    if not 0<alpha<1:
        raise ValueError("Invalid level")
    if len(points) not in (3,4):
        return {},Fraction(0)
    _,buckets=grid(profile)
    tally=Counter(points)
    base=[]
    upgrades=[]
    for j,(n,s,m,_) in enumerate(c.TABLES):
        four,three=volumes(j,tally,buckets[j])
        unit=Fraction(m,comb(n,2)*comb(s,2))
        if four:
            base.append((four*unit,j,4))
            if not exact:
                upgrades.append(((three-four)*unit,j))
        elif three and not exact:
            base.append((three*unit,j,3))
    total=Fraction(0)
    threshold={}
    for mass,j,k in sorted(base):
        if nextafter(float(total+mass),inf)<=alpha:
            total+=mass
            threshold[j]=k
    for extra,j in sorted(upgrades):
        if j in threshold and nextafter(float(total+extra),inf)<=alpha:
            total+=extra
            threshold[j]=3
    return threshold,total


class CoordinateReader:
    def __init__(self,reader,profile="I"):
        if not isinstance(reader,c.CityReader):
            raise TypeError("Expected CityReader")
        self.reader=reader
        self.profile=profile
        self.points,self.buckets=grid(profile)

    def read(self,observed,*,alpha=.001,exact=False):
        threshold,mass=plan(observed,self.profile,alpha,exact=exact)
        def reject(reason):
            return c.CityResult(False,0,None,1.,reason,len(observed))
        if not threshold:
            return reject("insufficient")
        tally=Counter(observed)
        hit=None
        for mode,k in threshold.items():
            pos={self.reader.inverse[idx] for pair in tally for idx in self.buckets[mode].get(pair,())}
            tried=set()
            for a,b in combinations(pos,2):
                slot=c.inverse_pair(mode,a,b)
                if slot is None or slot in tried:
                    continue
                tried.add(slot)
                locations=(self.points[self.reader.key.order[j]] for j in c.positions(mode,slot))
                matched=sum((Counter(locations)&tally).values())
                if matched>=k:
                    if hit is not None:
                        return reject("ambiguous")
                    hit=c.CityResult(True,8*mode,slot if mode else None,nextafter(float(mass),inf),
                                     "payload" if mode else "presence",len(observed),matched)
        return hit or reject("outside")

    def detect(self,text,*,alpha=.001,exact=False):
        return self.read(extract(text),alpha=alpha,exact=exact)
