"""Small suffix table for the balanced mixture in mix.json."""

from math import comb

import numpy as np

from .index import N


STEP=4


class CyclicIndex:
    """Abstract ID x in 1..40 gets residue points[x-1] in 0..q-1."""

    def __init__(self,k,entry):
        self.k=k
        self.q=q=int(entry["mod"])
        self.points=p=tuple(entry["points"])
        if k not in (11,15) or len(p)!=N or len(set(p))!=N:
            raise ValueError("unexpected label family")
        self.locate={(x-y)%q:(i,j) for i,x in enumerate(p,1)
                     for j,y in enumerate(p,1) if i!=j}
        if len(self.locate)!=N*(N-1):
            raise ValueError("repeated difference")
        self.blocks=[]
        v=np.zeros((k+1,q),dtype=np.uint32)
        v[0,0]=1
        for start in range(N-STEP,-1,-STEP):
            # Store only attainable rows at the next block boundary.
            first=max(0,k-start-STEP)
            last=min(k,N-start-STEP)
            table=v[first:last+1].copy()
            table.flags.writeable=False
            cells=[]
            for mask in range(1<<STEP):
                subset=tuple(start+i+1 for i in range(STEP) if mask & (1<<i))
                cells.append((len(subset),self.color(subset),subset))
            self.blocks.append((start,first,table,tuple(cells)))
            for j in range(start,start+STEP):
                if v.max() >= (1<<31):
                    raise OverflowError("row outside proven design")
                v[1:]+=np.roll(v[:-1],p[j],axis=-1)
        self.blocks.reverse()
        self.counts=v[k].copy()
        self.counts.flags.writeable=False
        self.total=int(self.counts.sum())
        if self.total!=comb(N,k) or int(self.counts.min())!=entry["minimum"]:
            raise ValueError("invalid design summary")
        self.nbytes=self.counts.nbytes+sum(t.nbytes for _,_,t,_ in self.blocks)

    def color(self,labels):
        return sum(self.points[z-1] for z in labels)%self.q

    def repair(self,top,target):
        delta=(target-self.color(top))%self.q
        if not delta:
            return top
        pair=self.locate.get(delta)
        if pair is None:
            return None
        x,y=pair
        if x in top or y not in top:
            return None
        return (top-{y})|{x}

    def rank(self,labels,target):
        if len(labels)!=self.k or self.color(labels)!=target:
            return None
        rank,r,goal=0,self.k,target
        for start,first,t,cells in self.blocks:
            if r==0:
                break
            mask=sum(1<<j for j in range(STEP) if start+1+j in labels)
            for i in range(mask):
                m,s,_=cells[i]
                row=r-m-first
                if 0<=row<len(t):
                    rank+=int(t[row,(goal-s)%self.q])
            m,s,_=cells[mask]
            r-=m
            goal=(goal-s)%self.q
        if r or goal:
            return None
        return rank

    def unrank(self,rank,target):
        if not 0<=rank<int(self.counts[target]):
            raise ValueError("invalid rank")
        r,goal=self.k,target
        labels=set()
        for _,first,t,cells in self.blocks:
            if r==0:
                break
            for m,s,sub in cells:
                row=r-m-first
                if not 0<=row<len(t):
                    continue
                new=(goal-s)%self.q
                skip=int(t[row,new])
                if rank>=skip:
                    rank-=skip
                    continue
                labels.update(sub)
                r-=m
                goal=new
                break
            else:
                raise AssertionError("exhausted a block before the target")
        if rank or r or goal:
            raise AssertionError("residual rank")
        return frozenset(labels)

