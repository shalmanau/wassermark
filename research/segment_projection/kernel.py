"""One fixed key, one normalized document partition.  All edges are public.

The finite-dimensional scorer can read a document directly. The batch class
only shares calculations across writers' candidates and experiment controls.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.special import ndtr

from research.fact_grouping.live_paths import segments
from research.semantic_s47.circle import length

GRID = 256
HARMONICS = 12


def points(sizes, bins=GRID):
    """Integer nearest endpoints using exact half-up rounding, or refusal."""
    if bins<2 or len(sizes)<2 or any(x<=0 or int(x)!=x for x in sizes):
        return None
    total=sum(map(int,sizes))
    pos=0
    out=[0]
    for v in sizes:
        pos+=int(v)
        cell=(2*bins*pos+total)//(2*total)
        if cell<=out[-1]:
            return None
        out.append(cell)
    return tuple(out)


def validate(cuts):
    if len(cuts)<3 or cuts[0] or np.any(np.diff(cuts)<=0):
        raise ValueError('Expected positive blocks from zero to the grid size')


def full(cuts):
    """Independent small dense reference."""
    validate(cuts)
    b=cuts[-1]
    result=np.zeros((b,b))
    for lo,hi in zip(cuts,cuts[1:]):
        result[lo:hi,lo:hi]=1./(hi-lo)
    return result


@lru_cache(maxsize=8)
def offsets(b):
    ix=np.arange(b)
    return (ix[None,:]-ix[:,None])%b


def orbit(cuts):
    """First row of the averaged projector on the cyclic orbit."""
    validate(cuts)
    b=cuts[-1]
    k=np.arange(b)
    w=np.diff(cuts)[:,None]
    return ((np.maximum(w-k,0)+np.maximum(w+k-b,0))/w).sum(axis=0)/b


def overlap(a,d):
    """Trace(P_a P_d), evaluated by a linear two-pointer traversal."""
    validate(a)
    validate(d)
    if a[-1]!=d[-1]:
        raise ValueError('Two grids must have a common scale')
    i=j=0
    result=0.
    while i<len(a)-1 and j<len(d)-1:
        x,y=a[i+1],d[j+1]
        z=min(x,y)-max(a[i],d[j])
        if z>0:
            result+=z*z/((x-a[i])*(y-d[j]))
        if x<=y:
            i+=1
        if y<=x:
            j+=1
    return result


def rho(a,d,mode='residual'):
    """Correlation over an independent key, before candidate selection."""
    k=overlap(a,d)
    n,m=len(a)-1,len(d)-1
    if mode=='constant':
        return (k-1)/np.sqrt((n-1)*(m-1))
    if mode!='residual':
        raise ValueError(mode)
    c,e=orbit(a),orbit(d)
    b=a[-1]
    norm2=(n-b*(c@c))*(m-b*(e@e))
    return (k-b*(c@e))/np.sqrt(norm2) if norm2>1.e-12 else 0.


def safe_normalize(x,norm):
    """All arrays here use explicit row or column broadcasting."""
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>1.e-10)


def harmonics(cuts):
    angles=(2*np.pi/cuts[-1])*np.multiply.outer(cuts[1:-1],np.arange(1,HARMONICS+1))
    f=np.r_[np.cos(angles).sum(axis=0),np.sin(angles).sum(axis=0)]
    return safe_normalize(f,np.linalg.norm(f))


def dense(cuts,mode='residual'):
    if mode=='harmonic':
        return harmonics(cuts)
    if mode=='constant':
        a=full(cuts)-1./cuts[-1]
    elif mode=='residual':
        a=full(cuts)-orbit(cuts)[offsets(cuts[-1])]
    else:
        raise ValueError(mode)
    return safe_normalize(a,np.linalg.norm(a))


def read(text, key):
    """Public test at a single observation, no other document or identifier."""
    key=np.asarray(key,float)
    if key.ndim!=2 or len(key)!=key.shape[1] or not np.isfinite(key).all():
        raise ValueError('Expected a finite square key')
    cuts=points([length(x) for x in segments(text)],len(key))
    if cuts is None:
        return 1.
    calc=Batch([cuts])
    if not calc.scale[0]:
        return 1.
    _,scores=calc.score(key[None])
    return float(ndtr(-scores[0,0]))


@dataclass
class Batch:
    """Scoring of many paths sharing one visible grid."""
    paths: list

    def __post_init__(self):
        if not self.paths:
            raise ValueError('Empty path batch')
        self.b=self.paths[0][-1]
        if any(s[-1]!=self.b for s in self.paths):
            raise ValueError('Different grid sizes')
        self.rows=np.array([orbit(x) for x in self.paths])
        self.n=np.array([len(x)-1 for x in self.paths])
        # Exact zeros need a small guard against floating point cancellation.
        norm2=self.n-self.b*np.einsum('ij,ij->i',self.rows,self.rows)
        self.scale=np.sqrt(np.where(norm2>1.e-10,norm2,0.))
        self.start=np.r_[0,np.cumsum(self.n[:-1])]
        self.lo=np.concatenate([x[:-1] for x in self.paths])
        self.hi=np.concatenate([x[1:] for x in self.paths])
        k=np.arange(self.b)
        self.cyclic=(k[:,None]*self.b+((k[:,None]+k)%self.b)).ravel()

    @cached_property
    def wave(self):
        return np.stack([harmonics(x) for x in self.paths])

    def score(self, keys):
        """Raw and shift-centered Gaussian scores, using block sums."""
        t,b,c=keys.shape
        if b!=c or b!=self.b:
            raise ValueError('Wrong key size')
        # Sum G[x,x+k] over x for each signed distance k modulo b.
        diag=np.take(keys.reshape(t,-1),self.cyclic,axis=1).reshape(t,b,b).sum(axis=1)
        prefix=np.zeros((t,b+1,b+1),float)
        tmp=prefix[:,1:,1:]
        np.cumsum(keys,axis=1,out=tmp)
        np.cumsum(tmp,axis=2,out=tmp)
        l,h=self.lo,self.hi
        rectangles=(prefix[:,h,h]-prefix[:,l,h]-prefix[:,h,l]+prefix[:,l,l])/(h-l)
        inner=np.add.reduceat(rectangles,self.start,axis=1)
        raw=(inner-prefix[:,b,b,None]/b)/np.sqrt(self.n-1)
        pure=safe_normalize(inner-diag@self.rows.T,self.scale)
        return raw,pure
