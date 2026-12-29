"""Analytic marginal law of each shifted symbol, given a fully observed path."""
import numpy as np

from .code import Q, W


def probabilities(tape):
    """P(Z=s | path). Each column is one of Q ordered field values."""
    r, p = tape.rate[:,None], tape.event[:,None]
    x = np.maximum(0.,-np.log(np.arange(1,Q)/Q)[None,:]-tape.elapsed[:,None])
    if not ((r>=0).all() and (r<=1.+1e-10).all() and (p>0).all() and (p<=1).all()):
        raise ValueError("invalid clock parameters")
    r = np.minimum(r,1.)
    with np.errstate(divide="ignore",over="ignore"):
        limit = -np.log1p(-p)
        t = np.minimum(limit,x / np.where(r>0.,r,1.))
    # For r=0, the idle (unwon) cell is exactly E=a+Exp(1).
    a = -np.expm1(-t)
    c = 1.-r
    b = np.where(c>0.,-np.expm1(-c*t)/np.where(c>0.,c,1.),t)
    survival = (a-tape.lost[:,None]*np.exp(-x)*b)/p
    survival = np.where(r>0.,survival,-np.expm1(-x))
    s = np.pad(survival,((0,0),(1,1)))
    s[:,0] = 1.
    pmf = -np.diff(s,axis=1)
    if not np.isfinite(pmf).all() or pmf.min(initial=0.) < -1e-11:
        raise ArithmeticError("invalid conditional cell law")
    pmf = np.maximum(pmf,0.)
    return pmf/pmf.sum(axis=1,keepdims=True)


def signal(tape):
    return probabilities(tape) @ W-W.mean()


def geometry(d, a):
    """Conditional mean shift of a fixed linear score in null standard deviations."""
    w = np.linalg.norm(a)
    return float((d @ a)/(np.std(W)*w)) if w>0. else 0.


def projection_bound(d, features):
    design = np.column_stack((np.ones(len(features)),features))
    fit = np.linalg.lstsq(design,d,rcond=1e-10)[0]
    return float(np.linalg.norm(design@fit)/np.std(W))
