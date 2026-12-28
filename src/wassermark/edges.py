"""H7. Blind pairwise order tests, independent of the original list length.

The null is over a random Gaussian key independent of the observed list.
Only the supplied, freely permutable rows can be reordered. No text is changed.
"""
from __future__ import annotations

from functools import lru_cache
import math
from operator import index

import numpy as np
from scipy.special import ndtr


def edge_key(seed,dim):
    if index(dim)<2:
        raise ValueError('at least two dimensions')
    return np.random.default_rng(seed).standard_normal((dim,dim))


def frame(x,*,rcond=1e-6):
    """Equivariant polar factor of *uncentered*, normalized rows."""
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or not x.shape[1] or not np.isfinite(x).all() or not 0<rcond<1:
        raise ValueError('expected finite item vectors and a valid tolerance')
    m,d=x.shape
    if not 2<=m<=d:
        return None
    scale=np.linalg.norm(x,axis=1)
    if scale.min()<=np.finfo(float).tiny:
        return None
    u,s,vt=np.linalg.svd(x/scale[:,None],full_matrices=False)
    if s[-1]<=max(s[0]*rcond,np.finfo(float).eps*max(m,d)*math.sqrt(m)):
        return None
    return u@vt


def edge_scores(x,key):
    key=np.asarray(key,dtype=float)
    u=frame(x)
    if u is None:
        return None
    if key.shape!=(u.shape[1],)*2 or not np.isfinite(key).all():
        raise ValueError('key dimension differs from encoder')
    return u@key@u.T


def _check(s):
    s=np.asarray(s,dtype=float)
    if s.ndim<2 or s.shape[-2]!=s.shape[-1] or s.shape[-1]<2 or not np.isfinite(s).all():
        raise ValueError('need finite square matrices, n>=2')
    return s


def path_z(s,*,center=True):
    s=_check(s)
    n=s.shape[-1]
    total=np.trace(s,offset=1,axis1=-2,axis2=-1)
    if not center:
        return total/math.sqrt(n-1)
    common=(s.sum(axis=(-2,-1))-np.trace(s,axis1=-2,axis2=-1))/n
    return (total-common)*math.sqrt(n)/(n-1)


def greedy(s):
    """Rows are read adaptively, each at most once. Seed vertex is item zero."""
    s=_check(s)
    n=s.shape[-1]
    shape=s.shape[:-2]
    z=s.reshape(-1,n,n)
    idx=np.arange(len(z))
    order=np.zeros((len(z),n),dtype=np.int32)
    used=np.zeros((len(z),n),dtype=bool)
    used[:,0]=True
    for j in range(1,n):
        row=z[idx,order[:,j-1]]
        choice=np.argmax(np.where(used,-np.inf,row),axis=1)
        order[:,j]=choice
        used[idx,choice]=True
    return order.reshape(*shape,n)


@lru_cache(maxsize=12)
def _states(n):
    states=np.arange(1<<n,dtype=np.int32)
    bits=1<<np.arange(n,dtype=np.int32)
    contains=(states[:,None]&bits)!=0
    size=contains.sum(1)
    result=[]
    for k in range(2,n+1):
        mask,end=np.nonzero(contains & (size==k)[:,None])
        result.append((mask.astype(np.int32),end.astype(np.int32),(mask^bits[end]).astype(np.int32)))
    return result


def exact(s):
    """Exact maximum-weight directed Hamiltonian path. No return to the start."""
    s=_check(s)
    if s.ndim!=2 or len(s)>16:
        raise ValueError('exact decoding is limited to one list, 2 <= n <= 16')
    n=len(s)
    dp=np.full((1<<n,n),-np.inf)
    previous=np.full(dp.shape,-1,dtype=np.int8)
    dp[1<<np.arange(n),np.arange(n)]=0.
    for mask,end,before in _states(n):
        values=dp[before]+s.T[end]
        best=values.argmax(1)
        dp[mask,end]=values[np.arange(len(best)),best]
        previous[mask,end]=best
    order=np.empty(n,dtype=np.int32)
    mask=(1<<n)-1
    end=int(dp[mask].argmax())
    for i in reversed(range(n)):
        order[i]=end
        old=end
        end=int(previous[mask,end])
        mask^=1<<old
    return order


def reorder_scores(s,order):
    """Equivalent to recomputing the polar frame after a pure reordering."""
    s=_check(s)
    a=np.asarray(order)
    n=s.shape[-1]
    if a.shape!=s.shape[:-1] or a.dtype.kind not in 'iu' or not (np.sort(a,axis=-1)==np.arange(n)).all():
        raise ValueError('order must be a permutation in each batch')
    x=np.take_along_axis(s,a[...,None],axis=-2)
    return np.take_along_axis(x,a[...,None,:],axis=-1)


def mark_edges(x,key,method='greedy'):
    if method not in ('greedy','exact'):
        raise ValueError('method must be greedy or exact')
    s=edge_scores(x,key)
    if s is None:
        return None
    return (greedy if method=='greedy' else exact)(s)


def detect_edges(x,key):
    """Return one-sided random-key p-value or conservative 1 on abstention."""
    s=edge_scores(x,key)
    return 1. if s is None else float(ndtr(-path_z(s)))
