"""One local length change in an EXP watermark, with a linear-time scan.

See research/edit_alignment/SCAN.md for the two-Poisson reflection argument.
The unknown location of the edit is part of the statistic, not an input.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.special import gammainc, gammaincc, gammaln

from .wordcode import MIN_WORDS, words


def scan_sf(m, t):
    """Tail for m+1 overlapping length-m sums in 2m independent Exp(1)s.

    Also conservative for the shared cells induced by a repeated observed ID
    in the two alignments, provided no window contains the same cell twice.
    """
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError('positive integer window size required')
    t = np.asarray(t, dtype=float)
    if np.any(np.isnan(t)):
        raise ValueError('not a number')
    z = np.where(np.isfinite(t) & (t > 0), t, 1.)
    q = gammaincc(m,z)
    tail = q * (2-q)
    if m > 1:
        pmf = np.exp(-z+(m-2)*np.log(z)-gammaln(m-1))
        gap = z*gammainc(m+1,z)-(m+1)*gammainc(m+2,z)
        tail = tail + pmf*np.maximum(gap,0.)
    return np.where(t<=0,1.,np.where(np.isposinf(t),0.,np.minimum(1.,tail)))


def peak_sums(a,b):
    """m+1 split locations, arbitrary independent leading batch dimensions."""
    a,b = np.asarray(a),np.asarray(b)
    if a.shape != b.shape or not a.ndim or a.shape[-1]==0:
        raise ValueError('equal nonempty lengths expected')
    inc=np.cumsum(a-b,axis=-1,dtype=float)
    return b.sum(axis=-1,dtype=float)+np.maximum(0.,inc.max(axis=-1))


def grid(cap):
    if cap < 1 or cap > 64:
        raise ValueError('out of range')
    scale=.25/(1-2.**-cap)
    yield 0,.5
    for d in range(1,cap+1):
        for sign in (-1,1):
            yield d*sign,scale*2.**-d


def contributions(u):
    v=np.asarray(u,dtype=float)
    # Interior points of a 52-bit cell. Use the conservative endpoint in
    # either direction. A uniform continuous draw in the cell dominates it.
    half_cell = 2.**-53
    return np.stack((-np.log(v+half_cell),-np.log1p(-(v-half_cell))))


@dataclass(frozen=True)
class Result:
    p: float
    guess: int | None
    shift: int
    p_naive: float
    naive_guess: int | None
    p_abs: float
    n: int


def detect(race,text,*,presence=False,cap=6):
    """Blind detection, with either a single positive tail or a binary message."""
    ids=race.ids(text)
    n=len(ids)
    if len(words(text))<MIN_WORDS or not n:
        return Result(1.,None,0,1.,None,1.,n)

    a=contributions([race.uniform(i,t) for i,t in enumerate(ids)])
    a=a[1:] if presence else a
    factor=1 if presence else 2
    best,naive=math.inf,math.inf
    guess,shift=None,0
    naive_guess=None
    p_abs=1.
    for d,weight in grid(cap):
        if d==0:
            score=gammaincc(n,a.sum(axis=-1))
            simple=score
            p_abs=min(1.,factor*float(score.min()))
        else:
            m=n+min(d,0)
            if m<=0:
                continue
            b=contributions([race.uniform(i+max(d,0),ids[i-min(d,0)]) for i in range(m)])
            b=b[1:] if presence else b
            maximum=peak_sums(a[:,:m],b)
            score=scan_sf(m,maximum)
            simple=(m+1)*gammaincc(m,maximum)
        arg=int(score.argmin())
        p=factor*float(score[arg])/weight
        if factor*float(simple.min())/weight < naive:
            naive=factor*float(simple.min())/weight
            naive_guess=None if presence else int(simple.argmin())
        if p<best:
            best,shift=p,d
            guess=None if presence else arg
    return Result(min(1.,best),guess,shift,min(1.,naive),naive_guess,p_abs,n)
