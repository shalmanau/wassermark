"""S52. Robust finite-grid design and exact null score thresholds."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

D = 4096
MAX_SCORE = 31
COST = 2/96


@dataclass(frozen=True)
class Fit:
    curve: np.ndarray
    low: float
    high: float
    pressure: float
    criterion: float


def objective(f,g,cost=COST):
    # Translation-invariant, convex. Shift the exponent for numeric stability.
    g = np.asarray(g,dtype=float)
    g = g-g.mean()
    return float(np.log(np.exp(g).mean())+np.log((f*np.exp(-g)).mean())+cost*np.ptp(g))


def design(f,cost=COST):
    f = np.asarray(f,dtype=float)
    if f.ndim!=1 or not f.size or not np.isfinite(f).all() or min(f)<=0 or not 0<=cost<=1:
        raise ValueError("Expected a positive density and a cost in [0,1]")
    f = f/f.mean()
    root = np.sqrt(f)
    tv = float(np.maximum(f-1,0).mean())
    if cost>=tv or tv<1.e-14:
        return Fit(np.zeros_like(f),1.,1.,tv,0.)
    lo,hi = float(root.min()),float(root.max())

    def endpoints(d):
        if d<=0:
            return lo,hi
        if d>=tv-1.e-15:
            return 1.,1.
        a = brentq(lambda a:float(np.maximum(a-f/a,0.).mean())-d,lo,1.,xtol=2.e-15)
        b = brentq(lambda b:float(np.maximum(f/b-b,0.).mean())-d,1.,hi,xtol=2.e-15)
        return a,b

    def residual(d):
        a,b = endpoints(d)
        return d-cost*float(np.clip(root,a,b).mean())

    pressure = brentq(residual,0,tv,xtol=2.e-15) if cost else 0.
    a,b = endpoints(pressure)
    curve = np.log(np.clip(root,a,b))
    return Fit(curve,a,b,pressure,objective(f,curve,cost))


def quantize(g):
    g = np.asarray(g,dtype=float)
    span = np.ptp(g)
    return (np.rint((g-g.min())*MAX_SCORE/span).astype(np.int16)
            if span>0 else np.zeros(len(g),dtype=np.int16))


def mixture(counts,bins=D):
    """Density relative to equal-probability cells under the ideal null."""
    counts = np.asarray(counts,dtype=float)
    if (counts.shape!=(25,) or not np.isfinite(counts).all() or
            min(counts)<0 or not counts.sum()>0):
        raise ValueError("Expected 25 non-negative frequency counts")
    u = np.linspace(0,1,bins+1)
    cdf = (counts/counts.sum())@(u[None,:]**np.exp2(np.arange(25)/4.)[:,None])
    return np.diff(cdf)*bins


def profiles(counts):
    f = mixture(counts)
    b = design(f)
    l = design(f,cost=0.)
    # Exact on the 12-bit grid, including representable equality.
    geo = np.array([sum(int(i)*8**q>=D*(8**q-7**q) for q in range(1,32))
                    for i in range(D)],dtype=np.int16)
    scores = dict(B=quantize(b.curve),L=quantize(l.curve),G=geo)
    meta = dict(low=b.low,high=b.high,pressure=b.pressure,criterion=b.criterion,
                robust_cost=COST,raw_criterion=objective(f,l.curve),
                tv=float(.5*abs(f-1).mean()))
    return scores,meta


def frequencies(table):
    a = np.asarray(table)
    if (a.ndim!=1 or len(a)==0 or a.dtype.kind not in "iu" or a.min()!=0 or
            a.max()>MAX_SCORE):
        raise ValueError("Nonnegative integer scores with minimum zero required")
    return tuple(int(k) for k in np.bincount(a.astype(int)))


@lru_cache(maxsize=8192)
def critical(freq,n,alpha):
    """Exact first acceptable sum via A(z) B'(z) = n A'(z) B(z), B=A^n."""
    alpha = Fraction(str(alpha))
    if n<0 or not 0<alpha<1 or min(freq)<0 or freq[0]<=0:
        raise ValueError("Invalid size, probability or distribution")
    total = sum(freq)**n
    target = total-(total*alpha.numerator//alpha.denominator)
    terms = [(j,v) for j,v in enumerate(freq) if j and v]
    coeff = [freq[0]**n]
    cumulative = coeff[0]
    for k in range(1,(len(freq)-1)*n+1):
        if cumulative>=target:
            return k
        numerator = sum(((n+1)*j-k)*v*coeff[k-j] for j,v in terms if j<=k)
        b,remainder = divmod(numerator,k*freq[0])
        if remainder or b<0:
            raise ArithmeticError("Invalid integer polynomial division")
        coeff.append(b)
        cumulative += b
    if cumulative!=total:
        raise ArithmeticError("Count normalization failed")
    return (len(freq)-1)*n+1
