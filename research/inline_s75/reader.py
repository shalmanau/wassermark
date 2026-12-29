"""Research-only one-text reader and cheapest-path writer. No production keys."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from random import Random

import numpy as np

from research.phrase_s65.patches import sentences
from wassermark.wordcode import words


P = 67_600
M = 676
HU = (ord("h")-97)*26 + ord("u")-97
METHODS = ("perm","sum","pairs")
INF = 10**8


@dataclass(frozen=True)
class Option:
    seq: tuple[str,...]
    text: str
    edits: int

    def __post_init__(self):
        if not self.seq or tuple(words(self.text))!=self.seq or self.edits<0:
            raise ValueError("each option must be one nonempty normalized sentence")


def label(seed,kind,*args):
    raw = "\0".join(("inline-S75-A",str(seed),kind,*map(str,args)))
    return int.from_bytes(sha256(raw.encode()).digest()[:16],"little")


def demo_shift(seed,p=P):
    """Reproducible illustration. Exact fresh-shift law is calculated separately."""
    return Random(label(seed,"demo-shift")).randrange(p)


class Book:
    def __init__(self,mode,seed,p=P):
        if mode not in METHODS or not 1<=p<=10**7:
            raise ValueError("unknown table family or size")
        self.mode,self.seed,self.p = mode,seed,p
        self.ids = np.arange(p,dtype=np.int32)
        self.moves = {}
        self.bridges = {}

    def bridge(self,x,y):
        if not x or not y or self.mode!="pairs":
            return 0
        if (x,y) not in self.bridges:
            self.bridges[x,y] = label(self.seed,"pair",x,y)%self.p
        return self.bridges[x,y]

    def move(self,i,seq):
        key = (i,seq)
        if key in self.moves:
            return self.moves[key]
        if self.mode=="pairs":
            token = sum(label(self.seed,"word",w) for w in seq)
            pair = sum(self.bridge(a,b) for a,b in zip(seq,seq[1:]))
            step = (token+pair)%self.p
        else:
            tag = label(self.seed,"sentence",i,*seq)
            if self.mode=="perm":
                forward = np.random.default_rng(tag).permutation(self.ids)
                backward = np.empty_like(forward)
                backward[forward] = self.ids
                step = (forward,backward)
            else:
                step = tag%self.p
        self.moves[key] = step
        return step

    def run(self,text):
        s,last = 0,None
        lines = sentences(text.strip())
        if not lines:
            return None
        for i,line in enumerate(lines):
            seq = tuple(words(line))
            if not seq:
                return None
            step = self.move(i,seq)
            if self.mode=="perm":
                s = int(step[0][s])
            else:
                s = (s+step+self.bridge(last,seq[0]))%self.p
            last = seq[-1]
        return s


def read(text,mode,seed,shift,p=P,m=M):
    """The only content input to the detector is the text it is asked to verify."""
    if not 1<=m<=p or not 0<=shift<p:
        raise ValueError("invalid alphabet or shift")
    final = Book(mode,seed,p).run(text)
    if final is None:
        return None
    target = (final+shift)%p
    return target if target<m else None


def half(book,rows,indices,state,reverse,budget):
    """Best path for each boundary state and, only for pairs, exposed end word."""
    paths = {(state,None):(0,())}
    for i in indices:
        nxt = {}
        for j,v in enumerate(rows[i]):
            step = book.move(i,v.seq)
            near, far = ((v.seq[-1],v.seq[0]) if reverse else (v.seq[0],v.seq[-1]))
            edge = far if book.mode=="pairs" else None
            for (s,w),(cost,tail) in paths.items():
                distance = cost+v.edits
                if distance>budget:
                    continue
                if book.mode=="perm":
                    t = int(step[int(reverse)][s])
                elif reverse:
                    t = (s-step-book.bridge(near,w))%book.p
                else:
                    t = (s+step+book.bridge(w,near))%book.p
                candidate = distance, ((j,)+tail if reverse else tail+(j,))
                if (t,edge) not in nxt or candidate<nxt[t,edge]:
                    nxt[t,edge] = candidate
        paths = nxt
    return paths


def meet(book,rows,budget,cut,target):
    left = half(book,rows,range(cut),0,False,budget)
    right = half(book,rows,range(len(rows)-1,cut-1,-1),target,True,budget)
    starts = sorted(set(k[1] for k in right))
    best = None
    for (state,last),(cost,a) in left.items():
        for first in starts:
            other = right.get(((state+book.bridge(last,first))%book.p,first))
            if other is None or cost+other[0]>budget:
                continue
            candidate = (cost+other[0],a+other[1])
            if best is None or candidate<best:
                best = candidate
    return best


def minimum(book,rows):
    """Independent forward min-plus recurrence on all end states."""
    a = np.full(book.p,INF,dtype=np.int32)
    a[0] = 0
    prev = {None:a}
    for i,row in enumerate(rows):
        layer = {}
        for v in row:
            step = book.move(i,v.seq)
            last = v.seq[-1] if book.mode=="pairs" else None
            if last not in layer:
                layer[last] = np.full(book.p,INF,dtype=np.int32)
            nxt = layer[last]
            for w,old in prev.items():
                if book.mode=="perm":
                    projected = old[step[1]]
                else:
                    projected = np.roll(old,step+book.bridge(w,v.seq[0]))
                np.minimum(nxt,projected+v.edits,out=nxt)
        prev = layer
    return np.minimum.reduce(tuple(prev.values()))


def render(rows,path):
    return " ".join(row[j].text.strip() for row,j in zip(rows,path,strict=True))
