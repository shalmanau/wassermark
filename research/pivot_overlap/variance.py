"""Exact-model overlap covariance for S50-H and its public deletion mask."""
from __future__ import annotations

import math
import numpy as np
from scipy.special import betainc, gammaln

from research.word_pivots.batch import required

ALPHAS = (.01,.001)
EPS_GRID = 270./(1<<52)


def histogram(x, *, chunk=128, lengths=None):
    """Count all unordered distinct row pairs by common groups and the two sizes."""
    n = np.diff(x.indptr)
    if lengths is not None:
        if lengths.shape!=n.shape or np.any(lengths<n):
            raise ValueError("original sizes smaller than the visible subset")
        n = lengths
    total = len(n)
    base = max(int(n.max(initial=0))+1,2)
    if base**3>=1<<63:
        raise ValueError("outside the public corpus scope")
    codes = np.empty((total*(total-1))//2,np.int64)
    used = 0
    xt = x.T.tocsr()
    for lo in range(0,total,chunk):
        product = (x[lo:lo+chunk]@xt).tocoo()
        keep = product.row+lo<product.col
        a,b = n[product.row[keep]+lo],n[product.col[keep]]
        c = product.data[keep].astype(np.int64)
        end = used+len(c)
        codes[used:end] = (c*base+np.minimum(a,b))*base+np.maximum(a,b)
        used = end
    del xt
    if not used:
        return np.zeros((4,0),dtype=np.int64)
    codes = codes[:used]
    codes.sort()
    breaks = np.r_[0,np.flatnonzero(codes[1:]!=codes[:-1])+1,used]
    parts = codes[breaks[:-1]]
    return np.array([parts//(base*base),parts//base%base,parts%base,np.diff(breaks)])


def sf(n,t):
    """Pr[sum of n geometric failures before success, p=1/8, >= t]."""
    n,t = np.broadcast_arrays(n,t)
    if np.any(n<0):
        raise ValueError("negative size")
    # scipy's incomplete beta is used only for the variance report.
    # All actual decisions use the production integer sum via required.
    return np.where(t<=0,1.,np.where(n>0,betainc(np.maximum(1,t),np.maximum(1,n),.875),0.))


def kernel(shared, lengths, thresholds, mean):
    """Rows are centered conditional expectations scaled by sqrt(common mass)."""
    if shared<1 or np.any(lengths<shared):
        raise ValueError("invalid overlap")
    maximum = int(thresholds[lengths].max())
    cap = min(maximum,math.ceil(300+7*shared+16*math.sqrt(56*shared)))
    s = np.arange(cap+1)
    weights = np.exp(gammaln(s+shared)-gammaln(s+1)-gammaln(shared)
                     +shared*math.log(.125)+s*math.log(.875))
    weights[-1] = sf(shared,cap)
    if cap<maximum and weights[-1]>1e-17:
        raise ArithmeticError("tail outside intended tolerance")
    if abs(weights.sum()-1)>2e-10:
        raise ArithmeticError("unstable common distribution")
    table = sf((lengths-shared)[:,None], thresholds[lengths,None]-s[None,:])
    return (table-mean[lengths,None])*np.sqrt(weights)[None,:]


def gram_entries(v,l,r):
    if len(l)*3>len(v)**2:
        return (v@v.T)[l,r]
    out = np.empty(len(l))
    for j in range(0,len(l),512):
        sl = slice(j,j+512)
        out[sl] = np.einsum("ij,ij->i",v[l[sl]],v[r[sl]])
    return out


def describe(matrix,alpha,pairs):
    """Variance of fraction accepted, averaging over iid continuous group uniforms."""
    n = np.diff(matrix.indptr)
    count = len(n)
    sizes = np.unique(n)
    lengths = sizes[sizes>0]
    maximum = int(n.max(initial=0))
    k = np.ones(maximum+1,np.int32)
    for m in lengths:
        k[m] = required(int(m),alpha)
    mu = sf(np.arange(len(k)),k)
    var = mu*(1.-mu)
    sigma = np.sqrt(var)
    diag = float(var[n].sum())
    denominator = count**2
    # Compute the full first-order ANOVA contribution. It applies to every
    # nonempty row, not just the pairs with a single common group.
    f = np.zeros_like(mu)
    if len(lengths):
        v = kernel(1,lengths,k,mu)
        gram = v@v.T
        f[lengths] = np.diag(gram)
    else:
        gram = np.zeros((0,0))
    remainder = var-np.arange(len(var))*f
    if np.min(remainder)<-1e-10:
        raise ArithmeticError("negative residual variance")
    remainder = np.maximum(0.,remainder)
    first = float((n*f[n]).sum())
    total,coarse,err = diag,diag,float(remainder[n].sum())
    shared,l,r,num = pairs
    boundaries = np.r_[0,np.flatnonzero(shared[1:]!=shared[:-1])+1,len(shared)]
    for lo,hi in zip(boundaries,boundaries[1:]):
        if lo==hi:
            continue
        c = int(shared[lo])
        a,b,mult = l[lo:hi],r[lo:hi],2*num[lo:hi]
        h = gram[np.searchsorted(lengths,a),np.searchsorted(lengths,b)]
        if c==1:
            cov = h
        else:
            active = np.union1d(a,b)
            bvec = kernel(c,active,k,mu)
            cov = gram_entries(bvec,np.searchsorted(active,a),np.searchsorted(active,b))
            span = (c*(c-1))*np.sqrt(remainder[a]*remainder[b]/(a*(a-1)*b*(b-1)))
            if np.any(np.abs(cov-c*h)>span+1e-10):
                raise ArithmeticError("ANOVA residual exceeded bound")
            err += float(mult@span)
        bound = c*sigma[a]*sigma[b]/np.sqrt(a*b)
        if np.any(cov>bound+1e-10) or np.any(cov< -1e-10):
            raise ArithmeticError("overlap inequality failed")
        first += float(mult@(c*h))
        coarse += float(mult@bound)
        total += float(mult@cov)
    load = matrix.T @ (sigma[n]/np.sqrt(np.maximum(n,1)))
    if not np.isclose(coarse,load@load,atol=1.e-7,rtol=1.e-10):
        raise ArithmeticError("different direct and pair load")
    if not first-1e-7<=total<=first+err+1.e-7:
        raise ArithmeticError("wrong aggregate projection")
    grid = float(n.mean()*EPS_GRID)
    return dict(level=alpha,mean=float(mu[n].mean()),variance=total/denominator,
                sd=math.sqrt(total)/count,sd_independent=math.sqrt(diag)/count,
                inflation=total/diag if diag else 1., sd_upper=math.sqrt(coarse)/count,
                first_order_fraction=first/total if total else 0.,first_order=first/denominator,
                residual_upper=err/denominator,diag=diag/denominator,
                grid_mean_error=grid,grid_variance_error=4*grid)


def moments(x):
    pairs = histogram(x)
    n = np.diff(x.indptr)
    df = np.asarray(x.sum(axis=0)).ravel()
    shared = int(pairs[-1].sum())
    incidence = int((df*(df-1)).sum())//2
    if incidence != int(pairs[0]@pairs[-1]):
        raise ArithmeticError("incidence and pairwise overlaps differ")
    return dict(n=len(n),size=int(n.sum()),active=int(np.count_nonzero(n)),
                max_size=int(n.max(initial=0)),unique=int(np.count_nonzero(df)),
                most_documents=int(df.max(initial=0)),pairs=shared,incidence=incidence,
                different_triples=int(pairs.shape[1]),laws=[describe(x,a,pairs) for a in ALPHAS])
