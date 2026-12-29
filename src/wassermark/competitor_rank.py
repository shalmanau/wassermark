"""S22e. Uniform lexical rank using relative shares of competing events.

The theoretical law assumes independent continuous fields per (address, token).
A proxy may depend on the complete fixed text, never on a marking key.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import digamma, gammaincc

from .local_race import LocalRace
from .walsh_clock import Decoding
from .wordcode import MIN_WORDS, words


def _check(q):
    if not 0. < q < 1.:
        raise ValueError("the observed class must have mass in (0,1)")


def _shares(r,h):
    r,h = np.asarray(r,dtype=float),np.asarray(h,dtype=float)
    if r.shape!=h.shape or r.ndim!=1:
        raise ValueError("inconsistent supports")
    for x in (r,h):
        if (np.any(x<0) or not np.isfinite(x).all() or
                not math.isclose(math.fsum(x),1.,rel_tol=1.e-10)):
            raise ValueError("competitor shares must sum to one")
    return r,h


def fisher_rank(e,a,offset=0.):
    """-log(1-R), stable for both very small and very large E/A."""
    if offset<0 or not math.isfinite(offset):
        raise ValueError("use a finite nonnegative hedge")
    y = np.asarray(e)/(offset+np.asarray(a))
    return -np.log(-np.expm1(-offset*y-np.log1p(y)))


def fisher_observed(e):
    return -np.log(-np.expm1(-np.asarray(e)))


def baseline_mean(q):
    _check(q)
    return float(digamma(1.+1./q)+np.euler_gamma)


def lower_mean(q,tv):
    _check(q)
    if not 0<=tv<=1:
        raise ValueError("impossible total variation distance")
    d = (1.-q)*tv
    return (-math.log(q)+(1.-tv)*(math.log1p(d)/d if d else 1.))/(1.-tv*q)


def survival(q,r,h,x):
    """Exact conditional survival given winner, including mismatched supports."""
    _check(q)
    r,h = _shares(r,h)
    if x==1.:
        return 0.
    if not 0.<=x<1.:
        raise ValueError("rank outside [0,1]")
    z = q*x/(1.-x)
    return 1./(1.+math.fsum(np.maximum(z*h-(1.-q)*r,0.)))


def conditional_mean(q,r,h):
    """Analytic integral over intervals between the sorted knots s r_j/h_j."""
    _check(q)
    r,h = _shares(r,h)
    pos = h>0
    qj = (1.-q)*r[pos]
    hj = h[pos]
    knots = qj/hj
    order = np.argsort(knots,kind="stable")
    a,b,start = 0.,1.,0.
    chunks = []

    def integrate(lo,hi):
        # Integrate 1/((q+z)*(b+a*z)). log1p is stable when b is close to a*q.
        slope = b-a*q
        ratio = (1./(a*(q+lo)) if math.isinf(hi)
                 else (hi-lo)/((q+lo)*(b+a*hi)))
        return math.log1p(slope*ratio)/slope if slope else ratio

    for j in order:
        top = float(knots[j])
        if top>start:
            chunks.append(integrate(start,top))
        a += float(hj[j])
        b -= float(qj[j])
        start = top
    chunks.append(integrate(start,math.inf))
    return math.fsum(chunks)


def token_clocks(race,ids,alternatives):
    """Obtain observed and aggregate competing clocks for a fixed canonical text."""
    addresses = LocalRace.addresses(ids)
    if len(set(addresses))!=len(ids) or len(alternatives)!=len(ids):
        raise ValueError("missing or repeated context")
    selected,minimum = [],[]
    for a,i,h in zip(addresses,ids,alternatives,strict=True):
        selected.append(-math.log(race.uniform(a,int(i))))
        if not h:
            minimum.append(math.nan)
            continue
        if (i in h or not math.isclose(math.fsum(h.values()),1.,rel_tol=1.e-10)
            or any(not v>0. for v in h.values())):
            raise ValueError("exclude the observed token and normalize competitors")
        minimum.append(min(-math.log(race.uniform(a,int(j)))/v for j,v in h.items()))
    return np.array(selected),np.array(minimum)


def values(e,a,offset=0.):
    """Rows with no alternatives retain the familiar observed U score."""
    out = fisher_observed(e)
    use = np.isfinite(a)
    out[use] = fisher_rank(e[use],a[use],offset)
    return out


def marker(reader,text,alternatives,*,offset=0.):
    """Drop-in candidate for width zero only. No change to either payload branch."""
    ids = reader.local.ids(text)
    n = len(ids)
    if len(words(text))<MIN_WORDS or not n:
        return Decoding(0,1.,1,0,0)
    e,a = token_clocks(reader.local,ids,alternatives)
    total = math.fsum(values(e,a,offset))
    return Decoding(0,float(gammaincc(n,total)),1,n,n)


def shrink(e,a,weight=.05):
    """S22f. Add a weak competitor term, then pivot by its exact null survival."""
    if not 0.<weight<1. or not math.isfinite(weight):
        raise ValueError("use a competitor weight strictly between zero and one")
    x = fisher_observed(e)
    t = x+weight*np.asarray(a)
    out = t+math.log1p(-weight)-np.log1p(-weight*np.exp(-(1./weight-1.)*t))
    return np.where(np.isnan(a),x,out)
