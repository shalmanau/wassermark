"""One-sided cap intersections, Hunter's coverage bound, replacement certificate."""
from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

from .geometry import centered, unit, norm, critical


def mst_angles(dirs):
    """Prim's algorithm including repeated directions and zero-weight edges."""
    n = len(dirs)
    if n < 2:
        return np.empty(0)
    angle = []
    best = np.full(n, -2.)
    index = 0
    for _ in range(n-1):
        best[index] = 2.
        near = dirs @ dirs[index]
        # Selected vertices are represented by a similarity strictly above 1.
        best = np.where(best > 1., best, np.maximum(best,np.clip(near,-1.,1.)))
        index = int(np.argmax(np.where(best>1.,-2.,best)))
        angle.append(math.acos(best[index]))
    return np.array(angle)


def intersection(theta, n, tau, intervals=4096):
    """Return left/right sums bracketing the joint probability in exact arithmetic."""
    theta = np.asarray(theta, float)
    left = .5*theta
    width = np.maximum(0., math.acos(tau)-left)
    shape = theta.shape
    low, high = np.zeros_like(theta), np.zeros_like(theta)
    for begin in range(0,theta.size,64):
        pick = slice(begin,begin+64)
        radius = width.ravel()[pick,None]
        phi = left.ravel()[pick,None] + radius*np.linspace(0.,1.,intervals+1)[None]
        val = np.maximum(0.,1.-(tau/np.cos(phi))**2)**((n-3)/2)
        lo = val[:,1:].mean(axis=1)*radius[:,0]/math.pi
        delta = (val[:,0]-val[:,-1])*(radius[:,0]/math.pi/intervals)
        low.ravel()[pick] = lo
        high.ravel()[pick] = lo+delta
    return low.reshape(shape),high.reshape(shape)


def bound(sizes, alpha=.01):
    """Coverage over an independent key. No translation or signal inspection."""
    n = sizes.shape[1]
    raw = centered(np.log(sizes))
    x = unit(raw[norm(raw)>1e-12])
    if not len(x):
        return dict(union=0., hunter=0., quadrature_bracket=0.)
    lo, hi = intersection(mst_angles(x), n, critical(n,alpha))
    # Coverage is at most K alpha minus a sum of intersections.
    return dict(union=min(1.,len(x)*alpha),
                hunter=float(min(1.,len(x)*alpha-lo.sum())),
                quadrature_bracket=float((hi-lo).sum()))


def letter_words(phrase):
    lower = unicodedata.normalize("NFKC",phrase).casefold()
    return [len(x) for x in re.findall(r"[^\W\d_]+", lower)]


def ranges(chains, counts):
    shortest = np.empty_like(counts)
    longest = np.empty_like(counts)
    for i, row in enumerate(chains):
        for j,t in enumerate(row):
            sizes = letter_words(t)
            assert sum(sizes) == counts[i,j]
            shortest[i,j] = counts[i,j]-max(sizes)+1
            longest[i,j] = counts[i,j]-min(sizes)+20
    return shortest,longest


def one_word(sizes, bounds, key, tau):
    selected = np.ones(len(key),bool)
    alt = sizes.copy()
    for b in bounds:
        for i in range(sizes.shape[1]):
            alt[:,i] = b[:,i]
            x = centered(np.log(alt))
            selected &= (x*key).sum(axis=1)>tau*norm(x)
            alt[:,i] = sizes[:,i]
    return selected
