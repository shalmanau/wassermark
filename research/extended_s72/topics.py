"""A required mention in each of four public ten-fact themes.

k=11 uses an explicit nonuniform distribution; k=15 can use equal masses.
This is a different law from the balanced mixture. Priority list only.
"""

from fractions import Fraction
from itertools import product
from math import comb, prod
import random

import numpy as np

from .channel import Hit, LEVELS, choose, number, payload
from .index import N, M, P, color, repair, shift


BOUNDARY, INTERIOR=0,1


def weights(k):
    return (10,9) if k==11 else (1,1)


def totals(k):
    result=[0,0]
    for counts in product(range(1,11),repeat=4):
        if sum(counts)==k:
            result[int(min(counts)>1)]+=prod(comb(10,x) for x in counts)
    return tuple(result)


def mass(counts,k):
    return sum(a*b for a,b in zip(counts,weights(k)))


def weight(counts,k):
    return weights(k)[int(min(counts)>1)] if min(counts) else 0


def max_price(k):
    high=0
    for a in product(range(11),repeat=4):
        if sum(a)!=k:
            continue
        value=weight(a,k)
        for i,j in product(range(4),repeat=2):
            mult=a[i]*(10-a[j])
            if not mult:
                continue
            b=list(a)
            b[i]-=1
            b[j]+=1
            value+=mult*weight(b,k)
        high=max(high,value)
    return Fraction(M*high,mass(totals(k),k))


class Catalog:
    """D[g,r,h] stores all legal and all strictly interior completions."""
    def __init__(self,groups,k):
        self.k=k
        self.groups=groups
        d=np.zeros((5,2,k+1,P,P),dtype=np.int64)
        d[-1,:,0,0,0]=1
        self.options=[]
        for i in range(3,-1,-1):
            # Add all subsets, subtract forbidden choices for this group.
            v=d[i+1].copy()
            for a in groups[i]:
                v[:,1:]+=np.roll(v[:,:-1], (a,a*a%P), (-2,-1))
            v-=d[i+1]
            for a in groups[i]:
                v[INTERIOR,1:]-=np.roll(d[i+1,INTERIOR,:-1],
                                          (a,a*a%P),(-2,-1))
            d[i]=v
            opts=[]
            for mask in range(1,1024):
                sel=frozenset(a for j,a in enumerate(groups[i]) if (mask>>j)&1)
                opts.append((sel,color(sel)))
            self.options.append(opts)
        self.options.reverse()
        # Row 0 counts all legal completions. Row 1 counts interior ones.
        d.flags.writeable=False
        self.d=d
        self.counts=np.stack((d[0,0,k]-d[0,1,k],d[0,1,k]))
        assert tuple(int(s.sum()) for s in self.counts)==totals(k)
        assert np.min(self.counts)>=0

    def ways(self,pos,kind,k,target,already):
        if k<0:
            return 0
        a,b=target
        all_count,inside=map(int,self.d[pos,:,k,a,b])
        if kind==INTERIOR:
            return 0 if already else inside
        return all_count if already else all_count-inside

    def unrank(self,kind,goal,rank):
        if not 0<=rank<int(self.counts[kind][goal]):
            raise ValueError("unassigned rank")
        r=self.k
        result=frozenset()
        boundary=False
        for i,opts in enumerate(self.options):
            for sel,h in opts:
                q=shift(goal,h)
                edge=boundary or len(sel)==1
                block=self.ways(i+1,kind,r-len(sel),q,edge)
                if rank>=block:
                    rank-=block
                    continue
                goal,boundary,r=q,edge,r-len(sel)
                result|=sel
                break
            else:
                raise AssertionError("exhausted options")
        assert rank==r==0 and goal==(0,0)
        return result

    def rank(self,labels,goal):
        if len(labels)!=self.k or color(labels)!=goal:
            return None
        parts=[labels.intersection(g) for g in self.groups]
        if not all(parts):
            return None
        kind=int(min(map(len,parts))>1)
        rank,r,edge=0,self.k,False
        for i,opts in enumerate(self.options):
            for sel,h in opts:
                q=shift(goal,h)
                more=edge or len(sel)==1
                if sel==parts[i]:
                    goal,edge,r=q,more,r-len(sel)
                    break
                rank+=self.ways(i+1,kind,r-len(sel),q,more)
        return kind,rank


class Topics:
    def __init__(self,seed,k):
        if k not in LEVELS:
            raise ValueError("unsupported experiment")
        self.k=k
        rng=random.Random(seed)
        self.perm=rng.sample(range(1,N+1),N)
        self.inverse={x:i for i,x in enumerate(self.perm)}
        self.catalog=Catalog([self.perm[i:i+10] for i in range(0,N,10)],k)
        b,i=self.catalog.counts
        wb,wi=weights(k)
        w=wb*b+wi*i
        if int(w.min())<M*max(wb,wi):
            raise AssertionError("catalog capacity is below its theoretical guarantee")
        self.target=divmod(choose(rng,[int(t) for t in w.flat]),P)
        value=int(w[self.target])
        n_b,n_i=int(b[self.target]),int(i[self.target])
        count,remainder=divmod(M*wb*n_b,value)
        count+=int(rng.randrange(value)<remainder)
        ids=[(0,j) for j in rng.sample(range(n_b),count)]
        ids.extend((1,j) for j in rng.sample(range(n_i),M-count))
        rng.shuffle(ids)
        self.ids=ids
        self.lookup={entry:j for j,entry in enumerate(ids)}

    def write(self,raw):
        kind,rank=self.ids[number(raw)]
        labels=self.catalog.unrank(kind,self.target,rank)
        return frozenset(self.inverse[x] for x in labels)

    def read_top(self,top):
        top=frozenset(top)
        if len(top)!=self.k or min(top)<0 or max(top)>=N:
            raise ValueError("top list needs k different valid positions")
        labels=repair(frozenset(self.perm[j] for j in top),self.target)
        if labels is None:
            return None
        m=self.lookup.get(self.catalog.rank(labels,self.target))
        if m is None:
            return None
        return Hit(payload(m),frozenset(self.inverse[j] for j in labels),True)

