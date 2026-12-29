"""S17. Select and read unordered pairs of typed names, cities and items.

The detector confirms the inventory of an invented example. It does not check
who ordered which item, the truth of a sentence, or the authorship of the rest.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from math import comb, isqrt, nextafter, inf
import secrets
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from . import entity_rs
from .paired_examples import L, payload, slot

Q=160
N=Q*Q*(Q-1)*(Q-2)//2
P=321_561_593
C=comb(Q,2)
MODES=("RS","Latin","Direct","Full")


def normalize(s):
    folded=unicodedata.normalize("NFC",s.casefold().replace("ё","е"))
    return "".join(c if 'а'<=c<='я' else "".join(x for x in unicodedata.normalize("NFD",c)
                   if not unicodedata.combining(x)) for c in folded)


@lru_cache(maxsize=1)
def vocabulary():
    data=json.loads(Path(__file__).with_suffix(".json").read_bytes())
    if len(data)!=3 or any(len(row)!=160 for row in data):
        raise ValueError("Invalid S17 vocabulary")
    return data


@lru_cache(maxsize=1)
def _lookup():
    result={}
    for role,rows in enumerate(vocabulary()):
        for i,row in enumerate(rows):
            for token in row['aliases']:
                result.setdefault(token,[]).append((role,i))
    return result


def extract(text):
    if not isinstance(text,str):
        raise TypeError("Provide plain text")
    table=_lookup()
    facts=(set(),set(),set())
    for word in re.findall(r"[^\W\d_]+",normalize(text)):
        for role,i in table.get(word,()):
            facts[role].add(i)
    return tuple(map(frozenset,facts))


def _pair(r):
    j=(1+isqrt(1+8*r))//2
    return r-j*(j-1)//2, j


def _rank(i,j):
    i,j=sorted((i,j))
    if not 0<=i<j:
        raise ValueError("A pair requires distinct indices")
    return j*(j-1)//2+i


def latin_unrank(rank,q=Q):
    """Include the final seven ranks for geometry tests only."""
    if type(rank) is not int or q<3 or not 0<=rank<comb(q,2)*q*(q-2):
        raise ValueError("Outside the Latin catalog")
    k,y2=divmod(rank,q-2)
    s,y=divmod(k,q)
    i,j=_pair(s)
    for skip in sorted((y,(y+i-j)%q)):
        y2+=y2>=skip
    return (i,y,(i+y)%q),(j,y2,(j+y2)%q)


def latin_rank(events,q=Q):
    a,b=sorted(events)
    if q<3 or any(len(event)!=3 or any(not 0<=u<q for u in event)
                  or (event[0]+event[1])%q!=event[2] for event in (a,b)):
        raise ValueError("Invalid elements of the Latin square")
    if any(i==j for i,j in zip(a,b,strict=True)):
        raise ValueError("Events must differ in all three fields")
    i,y,_=a
    j,y2,_=b
    return (_rank(i,j)*q+y)*(q-2)+y2-int(y<y2)-int((y+i-j)%q<y2)


@dataclass(frozen=True,repr=False)
class EntityKey:
    permutations: entity_rs.EntityKey
    a: int
    b: int
    offset: int

    def __post_init__(self):
        if (len(self.permutations)!=3 or any(len(row)!=Q or set(row)!=set(range(Q))
            or any(type(j) is not int for j in row) for row in self.permutations)):
            raise ValueError("Each type needs an entire independent permutation")
        if not (all(type(v) is int for v in (self.a,self.b,self.offset))
                and 0<self.a<P and 0<=self.b<P and 0<=self.offset<C**3):
            raise ValueError("Invalid rank parameters")


def key(seed=None):
    if seed is None:
        rng=secrets.SystemRandom()
        perms=tuple(tuple(rng.sample(range(Q),Q)) for _ in range(3))
        return EntityKey(perms,rng.randrange(1,P),rng.randrange(P),rng.randrange(C**3))
    if type(seed) is not int or seed<0:
        raise ValueError("Use a nonnegative demonstration seed")
    rng=np.random.default_rng([632110,seed])
    perms=tuple(tuple(map(int,rng.permutation(Q))) for _ in range(3))
    return EntityKey(perms,int(rng.integers(1,P)),int(rng.integers(P)),int(rng.integers(C**3)))


def _events(k,code,method):
    if method in ("RS","Full"):
        return entity_rs.encode(k.permutations,code)
    if method=="Latin":
        rows=latin_unrank((code-k.b)*pow(k.a,-1,P)%P)
    elif method=="Direct":
        t=(k.offset+code)%(C**3)
        rows=tuple(zip(*(_pair(t//(C**i)%C) for i in range(3)),strict=True))
    else:
        raise ValueError("Unknown carrier")
    return tuple(tuple(m[i] for i,m in zip(row,k.permutations,strict=True)) for row in rows)


def select(k,bits=0,value=None,*,method="RS"):
    return _events(k,slot(bits,value),method)


def terms(events,lang="en",*,inflected=False):
    if lang not in ("en","ru"):
        raise ValueError("Choose en or ru")
    col="form" if inflected and lang=="ru" else lang
    table=vocabulary()
    return tuple(tuple(table[r][v][col] for r,v in enumerate(event)) for event in events)


def story(events,lang="en"):
    (who,where,what),(person,town,item)=terms(events,lang,inflected=True)
    if lang=="ru":
        return (f"Представим таблицу заказов. {who} из {where} заказывает {what}, "
                f"а {person} из {town} выбирает {item}. Если отсортировать один столбец "
                "и оставить остальные на месте, покупки могут оказаться у чужих получателей. "
                "Поэтому при сортировке нужно перемещать строки целиком.")
    def article(w):
        return ("an " if w[0] in "aeio" or w=="umbrella" else "a ")+w
    return (f"Suppose {who} from {where} orders {article(what)}, while {person} from {town} "
            f"chooses {article(item)}. Sorting just the product column could send each purchase "
            "to the wrong customer. Move entire rows together to keep each order intact.")


def _inverted(k):
    """One bounded sparse posting list per dictionary entry, independent of input."""
    acc=[[[] for _ in range(Q)] for _ in range(3)]
    inv=pow(k.a,-1,P)
    for s in range(L):
        for event in latin_unrank((s-k.b)*inv%P):
            for r,i in enumerate(event):
                acc[r][k.permutations[r][i]].append(s)
    return tuple(tuple(np.asarray(values,dtype=np.int32) for values in row) for row in acc)


def _direct(k,facts):
    if any(len(part)!=2 for part in facts):
        return {}
    s=sum(C**i*_rank(*(m.index(v) for v in part))
          for i,(m,part) in enumerate(zip(k.permutations,facts,strict=True)))
    code=(s-k.offset)%(C**3)
    return {code:6} if code<L else {}


@lru_cache(maxsize=4096)
def tail_count(lengths,t,q=Q):
    """Integer numerator of a three-type hypergeometric overlap tail."""
    if len(lengths)!=3 or q<2 or any(type(s) is not int or not 0<=s<=q for s in lengths):
        raise ValueError("Require counts of three bounded sets")
    hist=[1]
    for m in lengths:
        updated=[0]*(len(hist)+2)
        for j in range(3):
            count=comb(m,j)*comb(q-m,2-j)
            for i,v in enumerate(hist):
                updated[i+j]+=count*v
        hist=updated
    return sum(hist[max(0,t):])


def bound(lengths,t):
    v=tail_count(tuple(lengths),t)*L
    return 0. if v==0 else min(1.,nextafter(v/C**3,inf))


@dataclass(frozen=True)
class Result:
    detected: bool
    bits: int
    value: int | None
    p: float
    reason: str
    sizes: tuple
    matched: int
    ties: int


class Reader:
    def __init__(self,k,*,method="RS"):
        if not isinstance(k,EntityKey) or method not in MODES:
            raise ValueError("Need one entity key and a known method")
        self.key=k
        self.method=method
        self._index=_inverted(k) if method=="Latin" else None

    def _candidates(self,facts):
        if self.method=="Direct":
            return _direct(self.key,facts)
        if self.method=="Latin":
            rows=[m[i] for m,s in zip(self._index,facts,strict=True) for i in s]
            if not rows:
                return {}
            n=np.bincount(np.concatenate(rows),minlength=L)
            return {int(i):int(n[i]) for i in np.flatnonzero(n>=4)}
        scores=entity_rs.candidates(self.key.permutations,facts)
        if self.method=="Full":
            scores={s:n for s,n in scores.items() if n==6}
        return scores

    def from_sets(self,facts,*,alpha=.001):
        if not 0<alpha<1 or len(facts)!=3:
            raise ValueError("Need three types and 0 < alpha < 1")
        facts=tuple(frozenset(part) for part in facts)
        if any(type(o) is not int or not 0<=o<Q for part in facts for o in part):
            raise ValueError("Each fact must refer to a known dictionary entry")
        sizes=tuple(map(len,facts))
        best=sum(min(s,2) for s in sizes)
        if best<4 or bound(sizes,best)>alpha:
            return Result(False,0,None,1.,"insufficient",sizes,0,0)
        scores=self._candidates(facts)
        if not scores:
            return Result(False,0,None,1.,"missing",sizes,0,0)
        t=max(scores.values())
        p=bound(sizes,t)
        codes=[s for s,v in scores.items() if v==t]
        if len(codes)!=1 or p>alpha:
            return Result(False,0,None,p,"tie" if len(codes)>1 else "outside",sizes,t,len(codes))
        bits,value=payload(codes[0])
        return Result(True,bits,value,p,"payload" if bits else "presence",sizes,t,1)

    def detect(self,text,*,alpha=.001):
        return self.from_sets(extract(text),alpha=alpha)
