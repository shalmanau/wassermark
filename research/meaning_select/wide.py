"""Vectorized enumeration of nonoverlapping edit sets. Research implementation."""
from bisect import bisect_right
from dataclasses import dataclass
import math
import numpy as np

from wassermark.meaning_select import _edges,_split

@dataclass
class Half:
    items: list
    ends: list
    counts: list
    values: np.ndarray
    prices: np.ndarray

    def trace(self,number):
        out=[]
        while number:
            i=bisect_right(self.counts,number)-1
            out.append(self.items[i][2].index)
            number-=self.counts[i]
        return out


def describe(rows,reverse=False):
    items=sorted([(-r.end,-r.start,r) if reverse else (r.start,r.end,r) for r in rows],
                 key=lambda x:(x[1],x[0],x[2].index))
    ends=[b for a,b,r in items]
    counts=[1]
    for i,(a,_,r) in enumerate(items):
        previous=bisect_right(ends,a,0,i)
        counts.append(counts[-1]+counts[previous])
    return items,ends,counts


def half(rows,reverse,limit):
    info=describe(rows,reverse)
    if info[-1][-1]>limit:
        chosen=[]
        for r in sorted(rows,key=lambda r:(r.price,r.index)):
            trial=describe([*chosen,r],reverse)
            if trial[-1][-1]<=limit:
                chosen.append(r)
                info=trial
        info=describe(chosen,reverse)
    items,ends,counts=info
    values=np.empty(counts[-1],dtype=np.uint64)
    prices=np.empty(counts[-1],dtype=np.float64)
    values[0]=prices[0]=0
    for i,(_,_,r) in enumerate(items):
        start,end=counts[i:i+2]
        values[start:end]=values[:end-start]^np.uint64(r.delta)
        prices[start:end]=prices[:end-start]+float(r.price)
    return Half(items,ends,counts,values,prices)


def search(choices,target,width,*,limit=2_000_000):
    if not 0<=width<=64 or not 0<=target<(1<<width):raise ValueError('unsupported compact width')
    if limit<1:raise ValueError('invalid budget')
    if target==0:return (),True
    rows=_edges(choices,width)
    size,cut=_split(rows)
    left=half(rows[:cut],False,limit)
    right=half(rows[cut:],True,limit)
    # Right paths come in nonincreasing order of their left boundary.
    # Combine adjacent blocks with the same set of compatible left paths.
    ready=[(left.counts[-1],1)]
    for i,(_,end,_) in enumerate(right.items):
        prefix=left.counts[bisect_right(left.ends,-end)]
        if ready[-1][0]==prefix:ready.pop()
        ready.append((prefix,right.counts[i+1]))
    winner=None
    start=0
    for count,end in ready:
        # Among equal projections keep the cheapest compatible left path.
        index=np.lexsort((left.prices[:count],left.values[:count]))
        table=left.values[index]
        wanted=right.values[start:end]^np.uint64(target)
        positions=np.searchsorted(table,wanted).clip(max=count-1)
        hits=np.nonzero(table[positions]==wanted)[0]
        if hits.size:
            a=index[positions[hits]]
            b=hits+start
            costs=left.prices[a]+right.prices[b]
            best=int(costs.argmin())
            result=float(costs[best]),int(a[best]),int(b[best])
            if winner is None or result<winner:winner=result
        start=end
    if winner is None:return None,size<=limit
    _,a,b=winner
    solution=tuple(sorted(left.trace(a)+right.trace(b)))
    prev=None
    residual=target
    for i in sorted(solution,key=lambda i:choices[i].start):
        x=choices[i]
        if prev is not None and x.start<prev:raise ArithmeticError('conflict')
        residual^=x.delta
        prev=x.end
    if residual&((1<<width)-1):raise ArithmeticError('invalid combination')
    return solution,size<=limit
