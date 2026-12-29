"""Choose complete variants, maximizing the worst of two sums."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np


@dataclass
class Bounds:
    choices: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    weight: np.ndarray
    transitions: np.ndarray


def at(terms, choices):
    """Terms contain per-sentence (candidates by keys) score arrays."""
    cols = np.arange(choices.shape[1])
    return np.array([s[idx, cols] for s,idx in zip(terms, choices, strict=True)])


def one(terms):
    return np.array([row.argmax(axis=0) for row in terms])


def dual(a, b, iterations=40) -> Bounds:
    """Upper bound by a convex relaxation, lower bound by adjacent decisions."""
    if not a or len(a) != len(b):
        raise ValueError("At least one pair of score tables required")
    ncols = a[0].shape[1]
    if any(x.shape != y.shape or x.shape[1] != ncols or not len(x)
           for x,y in zip(a,b,strict=True)):
        raise ValueError("Incompatible score tables")
    if any(not (np.isfinite(x).all() and np.isfinite(y).all()) for x,y in zip(a,b)):
        raise ValueError("Nonfinite score")
    scale = sqrt(len(a))
    d = [x-y for x, y in zip(a,b)]

    def side(weight):
        m = [y + weight*diff for y,diff in zip(b,d)]
        picks = one(m)
        slopes = at(d,picks).sum(axis=0)
        value = at(m,picks).sum(axis=0)
        return picks, slopes, value

    lo = np.zeros(ncols)
    hi = np.ones(ncols)
    for _ in range(iterations):
        lam = (hi + lo) / 2
        _, slopes, _ = side(lam)
        move = slopes < 0
        lo = np.where(move, lam, lo)
        hi = np.where(move, hi, lam)
    left, _, ul = side(lo)
    right, _, ur = side(hi)
    upper = np.minimum(ul,ur) / scale
    a0, b0 = at(a,left), at(b,left)
    a1, b1 = at(a,right), at(b,right)
    x, y = a0.sum(axis=0), b0.sum(axis=0)
    best = np.minimum(x,y)
    stop = np.zeros(ncols,dtype=int)
    for j in range(len(a)):
        x += a1[j]-a0[j]
        y += b1[j]-b0[j]
        value = np.minimum(x,y)
        stop = np.where(value > best,j+1,stop)
        best = np.maximum(value,best)
    chosen = np.where(np.arange(len(a))[:,None] < stop,right,left)
    lower = np.minimum(at(a,chosen).sum(axis=0),at(b,chosen).sum(axis=0))/scale
    if np.any(lower > upper + 1e-10):
        raise ArithmeticError("Invalid upper certificate")
    return Bounds(chosen,lower,upper,(hi+lo)/2,(right != left).sum(axis=0))
