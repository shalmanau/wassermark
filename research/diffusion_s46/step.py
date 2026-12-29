"""Reversible switches after an exponential race (S46-K).

The sorted head masses keep their original scale. Other candidates may
win the exponential race, but neither propose nor participate in swaps.
"""
from __future__ import annotations

import numpy as np


def _check(p):
    p=np.asarray(p,dtype=float)
    if (p.ndim!=1 or not 1<=p.size<=64 or not np.isfinite(p).all()
        or p.min()<=0 or np.any(np.diff(p)>0) or p.sum()>1.+2e-13):
        raise ValueError("one to sixty-four positive, descending head probabilities required")
    return p


def _phi(rate,width):
    """Integral of exp(-rate * t) between 0 and width, including zero rate."""
    return np.divide(-np.expm1(-rate*width),rate,out=np.broadcast_to(width,rate.shape).copy(),
                     where=rate>0.)


def integrals(p,levels):
    """D[batch,h,j], split before the first feasible head j at every prior crossing.

    The integration stops at t=746 where exp(-t) underflows binary64.
    Its total omitted mass per conditional row is less than exp(-746).
    """
    p=_check(p)
    b=np.asarray(levels,dtype=float)
    if b.ndim!=1 or not ((b>0)&(b<1)).all():
        raise ValueError("interior CDF levels required")
    L=-np.log(b)[:,None,None]
    with np.errstate(over="ignore"):
        ends=np.minimum(L/p[None,:,None],746.)
    starts=np.zeros_like(ends)
    starts[:,1:]=ends[:,:-1]
    widths=ends-starts
    h,j=np.triu_indices(len(p))
    v=np.r_[0.,np.cumsum(p)]
    # Only k in [h,j) have a positive lower bound on E_k - p_k*t.
    others=(v[j]-v[h])[None,:]
    rate=np.maximum(0.,1.-others)
    rate2=np.maximum(0.,rate-p[j][None,:])
    s,w=starts[:,h,0],widths[:,h,0]
    offset=-(j-h)*L[:,:,0]-rate*s
    # Clipping the final near-cancellation gives an absolute, not relative,
    # approximation for extremely small transition probabilities.
    integral=_phi(np.broadcast_to(rate,w.shape),w)
    integral-=np.exp(np.minimum(0.,p[j]*s-L[:,:,0]))*_phi(np.broadcast_to(rate2,w.shape),w)
    d=np.zeros((len(b),len(p),len(p)))
    d[:,h,j]=np.exp(offset)*np.maximum(0.,integral)
    return d


def proposals(p,levels):
    """Off-diagonal P(original winner=i, first passing head=j)."""
    p=_check(p)
    d=integrals(p,levels)
    after=np.cumsum(d[:,::-1,:],axis=1)[:,::-1,:]
    values=np.broadcast_to(after[:,0:1,:],after.shape).copy()
    i,j=np.triu_indices(len(p),1)
    values[:,i,j]=after[:,i+1,j]
    ii=np.arange(len(p))
    values[:,ii,ii]=0.
    return values*p[None,:,None]


def acceptance(matrix):
    rev=np.swapaxes(matrix,-2,-1)
    return np.divide(np.minimum(matrix,rev),matrix,out=np.zeros_like(matrix),where=matrix>0.)


def promote(p,i,levels,times):
    """Conditional switch probability on *failed* projected winners i.

    The threshold may vary by draw. The caller must pass T = -log(U_i)/p_i,
    conditional on winner i. Values on passing winners are set to zero.
    """
    p=_check(p)
    levels,times=np.broadcast_arrays(np.asarray(levels,float),np.asarray(times,float))
    if not 0<=i<len(p) or np.any(times<0) or not np.isfinite(times).all():
        raise ValueError("invalid conditional draw")
    if not np.all((levels>0)&(levels<1)):
        raise ValueError("interior levels required")
    shape=levels.shape
    levels,times=levels.ravel(),times.ravel()
    out=np.zeros_like(times)
    if i+1==len(p) or p[i+1]==p[-1]==p[i]:
        return out.reshape(shape)
    eligible=np.flatnonzero(times*p[i]>-np.log(levels))
    if not len(eligible):
        return out.reshape(shape)
    levels,times=levels[eligible],times[eligible]
    unique,idx=np.unique(levels,return_inverse=True)
    # J must follow i on failed rows. The reverse proposal requires head i
    # to be the first passing one, independent of which later class won.
    d=integrals(p,unique)
    forward=p[i]*d[:,i+1:,i+1:].sum(axis=1)
    reverse=d[:,:,:i+1].sum(axis=1)[:,i:i+1]*p[i+1:]
    alpha=np.divide(np.minimum(forward,reverse),forward,out=np.zeros_like(forward),where=forward>0.)
    g=np.maximum(0.,-np.log(levels)[:,None]-times[:,None]*p[i+1:])
    first=-np.expm1(-g)
    first[:,1:]*=np.exp(-np.cumsum(g[:,:-1],axis=1))
    out[eligible]=np.minimum(1.,np.sum(first*alpha[idx],axis=1))
    return out.reshape(shape)


def switch(p,clock,beta,u):
    """Given clocks E=-log(U) for heads, swap if their EXP winner won globally.

    The caller must skip this routine if a non-head won the original race.
    u is a private uniform draft, independent of clocks.
    """
    p=_check(p)
    clock=np.asarray(clock,dtype=float)
    if clock.shape!=p.shape or not np.isfinite(clock).all() or clock.min()<0:
        raise ValueError("invalid clocks")
    if not 0<=beta<=1 or not 0<=u<1:
        raise ValueError("invalid control inputs")
    with np.errstate(over="ignore"):
        i=int(np.argmin(clock/p))
    if not 0<beta<1:
        return i
    candidates=np.flatnonzero(clock<=-np.log(beta))
    if not len(candidates) or candidates[0]==i:
        return i
    j=int(candidates[0])
    m=proposals(p,[beta])[0]
    return j if m[i,j]*u < min(m[i,j],m[j,i]) else i
