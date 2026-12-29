"""Exhaustive least-cost search on a bounded Cartesian product of edits."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from wassermark.sentence_bytes import SentenceBytes
from wassermark.wordcode import words
from .channel import Reader
from .drafts import render

LIMIT = 1<<19


@dataclass(frozen=True)
class Choice:
    body: str
    edit: int
    cost: int


@dataclass(frozen=True)
class Written:
    text: str
    changed: int
    edit: int
    cost: int
    choices: tuple[int,...]


def choices(row,mode="full"):
    if mode not in ("full","lexical","pair"):
        raise ValueError("unrecognized editor option")
    result = []
    for slot in row["slots"]:
        cand = [Choice(slot["body"],0,0)]
        for opt in slot["eligible"]:
            if opt["keep"] or mode=="lexical":
                c = 10*opt["edit"]+5+math.ceil(20*(1-opt["entail"]))
                cand.append(Choice(opt["body"],opt["edit"],c))
                if mode=="pair":
                    break
        result.append(tuple(cand))
    return tuple(result)


def partition(groups,limit):
    if limit<1 or any(len(group)==0 for group in groups):
        raise ValueError("empty Cartesian product")
    counts = [len(g) for g in groups]
    sides = [[],[]]
    sizes = [1,1]
    for i in sorted(range(len(groups)),key=lambda i:-counts[i]):
        k = int(sizes[0]>sizes[1])
        sides[k].append(i)
        sizes[k] *= counts[i]
    for side,size in zip(sides,sizes,strict=True):
        while size>limit:
            i = max(side,key=lambda i:counts[i])
            size //= counts[i]
            counts[i] -= 1
            size *= counts[i]
    return sides,counts


class Half:
    def __init__(self,indices,groups):
        self.indices = indices
        self.groups = groups
        self.s = np.zeros(1,dtype=np.uint64)
        self.cost = np.zeros(1,dtype=np.int64)
        for i in indices:
            if len(groups[i])==1:
                if groups[i][0][1].cost:
                    raise ValueError("source should always be admissible at zero cost")
                self.s ^= groups[i][0][0]
                continue
            states = np.array([s for s,_ in groups[i]],dtype=np.uint64)
            prices = np.array([v.cost for _,v in groups[i]],dtype=np.int64)
            self.s = (self.s[:,None]^states).ravel()
            self.cost = (self.cost[:,None]+prices).ravel()

    def indices_for(self,offset,ids):
        for i in reversed(self.indices):
            offset,ids[i] = divmod(offset,len(self.groups[i]))
        if offset:
            raise IndexError("invalid mixed-radix state")


def solve(a,b,target,width):
    """Sort by masked syndrome then cost. Only the cheapest match on b is needed."""
    if not 1<=width<=64 or not 0<=target<1<<width:
        raise ValueError("invalid requested syndrome")
    mask = np.uint64((1<<width)-1)
    right = b.s&mask
    order = np.lexsort((b.cost,right))
    sorted_s = right[order]
    seek = (a.s&mask)^np.uint64(target)
    pos = np.searchsorted(sorted_s,seek)
    np.minimum(pos,len(order)-1,out=pos)
    left = np.flatnonzero(sorted_s[pos]==seek)
    if not len(left):
        return None
    right = order[pos[left]]
    prices = a.cost[left]+b.cost[right]
    j = int(prices.argmin())
    return int(left[j]),int(right[j]),int(prices[j])


class Grid:
    """Any prefiltered full sentences are admissible, including the draft itself."""

    def __init__(self,reader,draft,options,limit=LIMIT):
        self.reader = reader
        self.draft = draft
        self.n = n = len(options)
        self.s24 = isinstance(reader,Reader)
        if not self.s24 and not isinstance(reader,SentenceBytes):
            raise TypeError("expected S24 or S12")
        if not 1<=n<=32 or n!=len(draft["slots"]):
            raise ValueError("expected 1 to 32 slots in source order")
        if self.s24:
            tables = reader.tables(n)
            maxd = max(reader.active(n).values())
        else:
            tables = reader.rows
            maxd = reader.widths[1]  # 16-bit is the largest S12 comparison here
        groups = []
        for i,opts in enumerate(options):
            if opts[0]!=Choice(draft["slots"][i]["body"],0,0):
                raise ValueError("initial version must be the unchanged source")
            representatives = {}
            for v in sorted(opts,key=lambda x:x.cost):
                z = reader.symbol(i,words(v.body)) if self.s24 else reader.symbol(v.body)
                syndrome = tables[i][z] & ((1<<maxd)-1)
                representatives.setdefault(syndrome,v)
            groups.append(list(representatives.items()))
        self.before = [len(row) for row in groups]
        sides,counts = partition(groups,limit)
        self.counts = counts
        self.groups = [g[:c] for g,c in zip(groups,counts,strict=True)]
        self.halves = tuple(Half(side,self.groups) for side in sides)

    def center(self,value,bits):
        if self.s24:
            if bits not in self.reader.active(self.n):
                return None
            return self.reader.center(self.n,value,bits)
        if bits not in (0,8,16):
            return None
        target,d = self.reader.center(value,bits)
        return (target,d) if d<=self.reader.rank_limit(self.n) else None

    def write(self,value,bits):
        center = self.center(value,bits)
        if center is None:
            return None
        pair = solve(*self.halves,*center)
        if not pair:
            return None
        ids = [0]*self.n
        for half,idx in zip(self.halves,pair[:2],strict=True):
            half.indices_for(idx,ids)
        chosen = [g[k][1] for g,k in zip(self.groups,ids,strict=True)]
        if sum(x.cost for x in chosen)!=pair[2]:
            raise ArithmeticError("mixed-radix reconstruction mismatch")
        text = render(self.draft,[x.body for x in chosen])
        hit = self.reader.decode(text)
        if not hit.detected or hit.value!=value or hit.bits!=bits:
            raise ArithmeticError("round trip failed")
        return Written(text,sum(int(i!=0) for i in ids),sum(x.edit for x in chosen),
                       pair[2],tuple(ids))
