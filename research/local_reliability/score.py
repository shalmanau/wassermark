"""Finite conditional calibration for S5-L with several observable event classes.

For fixed group sizes the null is a sum of independent, discrete random scores.
No likelihood assumption about the generator is needed for that calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.special import gammaincc

from wassermark.local_race import LocalRace
from wassermark.walsh_clock import Q, B, PARITY, WEIGHTS, Decoding, fwht
from wassermark.walsh_local import cell
from wassermark.wordcode import MIN_WORDS, words

LEVELS=np.arange(Q)
NO_SIGNAL=(0,)*Q
FIXED=tuple(map(int,WEIGHTS))


def pava(data):
    """Unweighted projection onto nondecreasing sequences."""
    stack=[]
    for y in data:
        stack.append((float(y),1))
        while len(stack)>1 and stack[-2][0]*stack[-1][1] > stack[-1][0]*stack[-2][1]:
            a,n=stack.pop()
            b,m=stack.pop()
            stack.append((a+b,n+m))
    return np.array([s/n for s,n in stack for _ in range(n)])


def table(likelihood):
    x=np.asarray(likelihood,dtype=float)
    if x.shape!=(Q,) or np.any(x<=0) or not np.isfinite(x).all():
        raise ValueError('positive weights required')
    log=np.rint(12*np.log(x)).astype(int)
    return tuple(map(int,log-log.min()))


def learned(hist):
    x=np.asarray(hist)
    if x.shape!=(Q,) or np.any(x<0):
        raise ValueError('expected a histogram')
    return table(pava(x+2.)*Q/(x.sum()+64.))


def theory(q=.25,h=.5):
    return table(1.-h+h*Q*np.diff(np.linspace(0,1,Q+1)**(1./q)))


def profiles(counts):
    a=learned(counts[0])
    b=learned(counts[1])
    c=learned(np.asarray(counts).sum(axis=0))
    return dict(base=(FIXED,FIXED), by_word=(a,b), common=(c,c), first=(FIXED,NO_SIGNAL),
                first_common=(c,NO_SIGNAL), analytic=(theory(),theory()))


def truth(symbols,rows,value):
    shifted=symbols.copy()
    for j in range(B):
        shifted^=PARITY[rows[:,j]&value].astype(shifted.dtype)<<j
    return shifted


def addresses(rows):
    a=np.zeros((len(rows),Q),dtype=np.uint16)
    for j in range(B):
        k=1<<j
        a[:,k:2*k]=a[:,:k]^rows[:,j,None]
    return a


@lru_cache(maxsize=32)
def signs(t):
    return fwht(t)[None,:]*(1-2*PARITY[LEVELS[:,None]&LEVELS[None,:]].astype(np.int64))


def all_scores(bits,addr,symbols,kind,tables):
    out=np.zeros(1<<bits,dtype=np.int64)
    signed=np.stack([signs(t) for t in tables])
    np.add.at(out,addr.ravel(),signed[kind,symbols].ravel())
    return fwht(out)//Q


class SumLaw:
    """Cache full arrays for nonnegative convolution. Not shared between threads."""
    def __init__(self,t):
        self.p=np.bincount(t)/Q
        self.rows=[np.ones(1)]
        self.survival={}

    def pmf(self,n):
        if not isinstance(n,(int,np.integer)) or n<0 or n>2048:
            raise ValueError('group size outside experimental range')
        while len(self.rows)<=n:
            self.rows.append(np.convolve(self.rows[-1],self.p))
        return self.rows[n]

    def sf(self,n):
        if n not in self.survival:
            self.survival[n]=np.cumsum(self.pmf(n)[::-1])[::-1]
        return self.survival[n]


@lru_cache(maxsize=24)
def law(t):
    return SumLaw(t)


def tail(tables,sizes,score):
    t,u=tables
    n,m=sizes
    if n<0 or m<0:
        raise ValueError('negative count')
    if score<=0:
        return 1.
    if u==t:
        n,m=n+m,0
    if u==NO_SIGNAL:
        m=0
    if score>n*max(t)+m*max(u):
        return 0.
    # Split the requested tail at each of the possible continuation scores.
    sf=law(t).sf(n)
    if m==0:
        p=sf[score] if score<len(sf) else 0.
    else:
        pmf=law(u).pmf(m)
        first=max(0,score-(len(sf)-1))
        last=min(score,len(pmf)-1)
        p=pmf[score+1:].sum()
        if first<=last:
            p+=np.dot(pmf[first:last+1],sf[score-last:score-first+1][::-1])
    # Round up for nonnegative convolution, accumulation and possible subnormal loss.
    bound=16*(n+m+1)*(max(max(t),max(u))+1)*np.finfo(float).eps
    return float(min(1.,p/(1.-bound)+1.e-200))


@dataclass
class Evidence:
    bits:int
    signs:np.ndarray
    labels:np.ndarray
    addr:np.ndarray
    kind:np.ndarray
    sizes:tuple[int,int]

    def statistic(self,tables):
        return all_scores(self.bits,self.addr,self.signs,self.kind,tables)

    def decode(self,tables,target=None):
        v=self.statistic(tables)
        guess=int(v.argmax())
        x=int(v[guess])
        p=tail(tables,self.sizes,x)
        n=len(self.kind)
        a=Decoding(guess,min(1.,len(v)*p),int(np.count_nonzero(v==x)),n,n)
        actual=None
        if target is not None:
            prob=p if x==v[target] else tail(tables,self.sizes,int(v[target]))
            actual=-math.log10(max(prob,1.e-200))
        return a,actual


def features(tokenizer,text):
    terms=words(text)
    if len(terms)<MIN_WORDS:
        raise ValueError('short input excluded from this experiment')
    sequence=tokenizer.encode(' '.join(terms),add_special_tokens=False)
    ids=sequence.ids
    kind=np.array([int(i>0 and not s.startswith('Ġ')) for i,s in enumerate(sequence.tokens)],dtype=np.uint8)
    sizes=tuple(map(int,np.bincount(kind,minlength=2)))
    if sizes[0]!=len(terms):
        raise ValueError('canonical word boundary mismatch')
    return list(zip(LocalRace.addresses(ids),ids,strict=True)),kind,sizes


def event_data(reader,text):
    events,kind,sizes=features(reader.local.tok,text)
    n=len(events)
    h={cell(a,z):1 for a,z in events}
    if len(h)!=n:
        raise ArithmeticError('duplicate cell')
    s=-math.fsum(math.log1p(-reader.local.uniform(a,z)) for a,z in events)
    plain=Decoding(0,float(gammaincc(n,s)),1,n,n)
    groups={}
    for b,field in reader.encoders.items():
        signs_,labels=field.tables(h)
        groups[b]=Evidence(b,signs_,labels,addresses(labels),kind,sizes)
    return plain,groups
