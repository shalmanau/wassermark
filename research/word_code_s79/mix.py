"""S79-M. Exact breakpoints for protected additive scores, known grids only."""

from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from .codec import MIN_WORDS, STEP, _number, words

SCALE=1<<20
GRID=(SCALE//4,SCALE,2*SCALE)


def matrix(rows,budget):
    vocab=sorted({w for row in rows for v in row for w in v.seq})
    ids={w:i+1 for i,w in enumerate(vocab)}
    nmax=sum(max(len(v.seq) for v in row) for row in rows)
    # This measurement only targets the small public grids.
    if len(vocab)>255 or nmax>180:
        raise ValueError("outside matrix cap")
    text=np.zeros((1,nmax),np.uint8)
    cost=np.zeros(1,np.uint16)
    n=np.zeros(1,np.int32)
    for row in rows:
        possible=cost[:,None]+np.array([v.edits for v in row],dtype=np.uint16)
        parent,opt=np.nonzero(possible<=budget)
        if len(parent)>1_500_000:
            raise ValueError("outside path cap")
        cost=possible[parent,opt]
        del possible
        n=n[parent]
        buf=np.empty((len(parent),nmax),np.uint8)
        np.take(text,parent,axis=0,mode="clip",out=buf)
        del parent
        text=buf
        for j,v in enumerate(row):
            ind=np.flatnonzero(opt==j)
            begin=n[ind]
            for k,w in enumerate(v.seq):
                text[ind,begin+k]=ids[w]
            n[ind]+=len(v.seq)
    if np.any(n<MIN_WORDS):
        raise ValueError("short path")
    # Strong sums cancel in all within-cluster differences.
    total=np.zeros(len(n),np.int32)
    for i,column in enumerate(text.T):
        weak=np.array([0]+[_number(79041,"weak",i,w)%SCALE for w in vocab],dtype=np.int32)
        total+=weak[column]
    return text,n,total


def gaps(text,n,total,phase):
    first=STEP-1+phase
    keys=(n,*text[:,first::STEP].T)
    order=np.lexsort((total,*keys))
    same=np.ones(len(order)-1,dtype=np.bool_)
    for values in keys:
        col=values[order]
        same&=col[1:]==col[:-1]
    d=np.diff(total[order])[same]
    return len(order)-len(d),d[d>0]


def gain(j,d,t):
    return Fraction(int(j*t+np.minimum(d,t).sum(dtype=np.int64)),int(j*(t+2*SCALE)))


def peak(j,d):
    if d.sum(dtype=np.int64)<=2*SCALE*j:
        return None,Fraction(1)
    vals=np.sort(d)
    m=np.arange(len(vals)-1,-1,-1,dtype=np.int64)
    derivative=(j+m)*(2*SCALE)-np.cumsum(vals,dtype=np.int64)
    i=np.searchsorted(-derivative,0)
    t=int(vals[i])
    return t,gain(j,d,t)


def run(arm,i,rows,budget,formal):
    text,n,total=matrix(rows,budget)
    assert len(n)==formal
    counts,lists=zip(*(gaps(text,n,total,f) for f in range(STEP)))
    j=sum(counts)
    d=np.concatenate(lists)
    t,best=peak(j,d)
    return dict(arm=arm,id=i,paths=formal,clusters=list(counts),positive_gaps=len(d),
                spread=int(d.sum(dtype=np.int64)),mean_span=round(float(d.sum())/SCALE/j,6),
                ratios=[round(float(gain(j,d,v)),6) for v in GRID],
                best_t=t,best_ratio=str(best),best=round(float(best),6))


def main():
    from research.inline_s75.run import records
    data=[]
    for arm,i,text,rows,formal,_ in records():
        info=run(arm,i,rows,len(words(text))//4,formal)
        print(arm,i,info["mean_span"],info["ratios"],info["best"],flush=True)
        data.append(info)
    Path(__file__).with_name("mix.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()
