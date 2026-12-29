"""Exact shift-weighted retention on finite sentence products.

The last run of unselected words is kept open until the next anchor. A path
with no projected symbols is refused, irrespective of its assigned hash.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np
from research.phrase_s65.engine import rank
from .projection import MODES, POLICIES, HU, SEEDS, shift

DTYPE=[("addr","i4"),("cost","u2"),("length","u2"),
       ("delete","u2"),("replace","u2"),("insert","u2")]


def sizes(rows,budget):
    """Cumulative counts by remaining budget."""
    ways=[[1]*(budget+1) for _ in range(len(rows)+1)]
    for i in reversed(range(len(rows))):
        for j in range(budget+1):
            ways[i][j]=sum(ways[i+1][j-v.edits] for v in rows[i] if j>=v.edits)
    return ways


def choose(rows,left,ordinal,ways=None):
    if ways is None:
        ways=sizes(rows,left)
    if not 0<=ordinal<ways[0][left]:
        raise IndexError(ordinal)
    path=[]
    for i,row in enumerate(rows):
        for j,v in enumerate(row):
            if v.edits>left:
                continue
            n=ways[i+1][left-v.edits]
            if ordinal<n:
                left-=v.edits
                path.append(j)
                break
            ordinal-=n
        else:
            raise AssertionError
    return path


def compose(rows,path):
    return "".join(row[j].text for row,j in zip(rows,path,strict=True))


def paths(rows,budget,p):
    @lru_cache(maxsize=16384)
    def advance(i,j,lead):
        """Close the final gap only on the last row."""
        cap=p.cap
        segment=[]
        gap=lead
        removed=outside=added=0
        for word in rows[i][j].seq:
            if not p.keep(word):
                gap+=1
                outside+=1
                continue
            if gap>cap:
                removed+=gap
            if gap>=cap:
                added+=gap+1
            segment.extend(["*"]*min(gap,cap))
            segment.append(word)
            gap=0
        if i+1==len(rows):
            if gap>cap:
                removed+=gap
            if gap>=cap:
                added+=gap+1
            segment.extend(["*"]*min(gap,cap))
            gap=0
        part=(" ".join(segment)+" ").encode() if segment else b""
        return gap,part,removed,outside,added

    def scan(i,left,body,gap,n,d,r,a):
        final=i+1==len(rows)
        for j,v in enumerate(rows[i]):
            if v.edits>left:
                continue
            remain=left-v.edits
            trail,part,de,re,ad=advance(i,j,gap)
            line=body+part
            count=n+len(v.seq)
            if final:
                yield (rank(line[:-1]) if line else -1,budget-remain,count,d+de,r+re,a+ad)
            else:
                yield from scan(i+1,remain,line,trail,count,d+de,r+re,a+ad)
    yield from scan(0,budget,b"",0,0,0,0,0)


def vectors(rows,budget,p):
    n=sizes(rows,budget)[0][budget]
    raw=np.fromiter(paths(rows,budget,p),dtype=DTYPE,count=n)
    if any((raw[k]>raw["length"]).any() for k in ("delete","replace")):
        raise ArithmeticError
    if (raw["insert"]>raw["length"]+1).any():
        raise ArithmeticError
    return raw


def table(raw,profile="letters",seeds=SEEDS):
    m,f=MODES[profile]
    size=m*f
    addr=raw["addr"]
    n=raw["length"]
    stable=np.minimum(np.minimum(raw["delete"]/n,raw["replace"]/n),raw["insert"]/(n+1))
    # Stable sort, then first path is lexicographically earliest among ties.
    indices=np.flatnonzero(addr>=0)
    residue=addr[indices]%size
    order=np.lexsort((-stable[indices],raw["cost"][indices],residue))
    values=residue[order]
    unique,start=np.unique(values,return_index=True)
    index=indices[order]
    take=index[start]
    upper=np.maximum.reduceat(stable[index],start) if len(start) else np.array([])
    pending={}
    if profile=="letters":
        for seed in seeds:
            target=(HU-shift(seed))%size
            i=np.searchsorted(unique,target)
            pending[str(seed)]=int(take[i]) if i<len(take) and unique[i]==target else None
    cover=len(take)/size
    def ave(a):
        return float(a.mean()) if len(a) else 0.
    return dict(possible=len(take),modulus=size,coverage=cover,joint=float(stable[take].sum()/size),
                upper_joint=float(upper.sum()/size),given_release=ave(stable[take]),
                delete=ave(raw["delete"][take]/n[take]),
                replace=ave(raw["replace"][take]/n[take]),
                insert=ave(raw["insert"][take]/(n[take]+1)),cost=ave(raw["cost"][take]),
                trials=pending)
