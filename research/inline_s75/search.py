"""One fixed profile and target, on streams of normalized words.

The dense recurrence keeps the cheapest suffix for each first word and
residue. The two-ended writer does not need to store this table.
"""
from __future__ import annotations

import numpy as np

from .law import split
from .reader import Book, INF, half


def coverage(costs,budget,width):
    """Integer count of successful shifts before optional post-validation."""
    idx = np.flatnonzero(costs<=budget)
    if not len(idx):
        return 0
    return int(np.minimum(width,np.diff(idx,append=idx[0]+len(costs))).sum())


def restore(rows,path):
    return "".join(row[j].text for row,j in zip(rows,path,strict=True))


def dimensions(rows,budget):
    if len(rows)<2:
        return dict(cut=0,a=1,b=len(rows[0]),n=sum(v.edits<=budget for v in rows[0]))
    return split([[v.edits for v in row] for row in rows],budget)


def sparse(book,rows,budget,cut,targets):
    """Exact minimum for a small interval of residues by joining the halves."""
    left = half(book,rows,range(cut),0,False,budget)
    right = half(book,rows,range(len(rows)-1,cut-1,-1),0,True,budget)
    starts = set(k[1] for k in right)
    best = None
    for (state,last),(cost,path) in left.items():
        for first in starts:
            subtotal = state+book.bridge(last,first)
            for target in targets:
                other = right.get(((subtotal-target)%book.p,first))
                if other is None or cost+other[0]>budget:
                    continue
                candidate = (cost+other[0],path+other[1])
                if best is None or candidate<best:
                    best = candidate
    return best


class Exact:
    """Dense backward DP, with lexicographic reconstruction on ties."""
    def __init__(self,book,rows):
        if not rows or book.mode!="pairs":
            raise ValueError("use a nonempty pair stream")
        self.book = book
        self.rows = rows
        self.layers = [None]*(len(rows)+1)
        empty = np.full(book.p,INF,dtype=np.int32)
        empty[0] = 0
        self.layers[-1] = {None:empty}
        for i in reversed(range(len(rows))):
            layer = {}
            for v in rows[i]:
                head = v.seq[0]
                dest = layer.get(head)
                if dest is None:
                    dest = layer[head] = np.full(book.p,INF,dtype=np.int32)
                step = book.move(i,v.seq)
                for w,old in self.layers[i+1].items():
                    rolled = np.roll(old,step+book.bridge(v.seq[-1],w))
                    np.minimum(dest,rolled+v.edits,out=dest)
            self.layers[i] = layer
        self.costs = np.minimum.reduce(tuple(self.layers[0].values()))

    def choose(self,budget,targets):
        best = min(int(self.costs[t]) for t in targets)
        if best>budget or best>=INF:
            return None
        book = self.book
        price = 0
        total = 0
        tail = None
        path = []
        for i,row in enumerate(self.rows):
            for j,v in enumerate(row):
                after = price+v.edits
                if after>best:
                    continue
                part = total+book.move(i,v.seq)+book.bridge(tail,v.seq[0])
                if any(after+int(rest[(t-part-book.bridge(v.seq[-1],w))%book.p])==best
                       for w,rest in self.layers[i+1].items() for t in targets):
                    price,total,tail = after,part,v.seq[-1]
                    path.append(j)
                    break
            else:
                raise ArithmeticError("lost a reachable suffix")
        assert price==best and total%book.p in targets
        return price,tuple(path)


def targets(profile,value,shift):
    return tuple((t-shift)%profile.p for t in profile.interval(value))


def write(rows,seed,profile,shift,value,budget):
    """A single blind writer call, without access to any reference text."""
    info = dimensions(rows,budget)
    book = Book("pairs",seed,profile.p)
    wanted = targets(profile,value,shift)
    if max(info['a'],info['b'])<=30000:
        return sparse(book,rows,budget,info['cut'],wanted)
    return Exact(book,rows).choose(budget,wanted)
