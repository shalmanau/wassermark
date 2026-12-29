"""Finite choices modulo common log scale, with no side information at read time."""
from __future__ import annotations

import math
import re
import unicodedata
import numpy as np

TAU = math.tau
PERIOD = 2 * math.log(1.5)


def length(text: str, words=False) -> int:
    text = unicodedata.normalize("NFKC", text).casefold()
    if words:
        return len(re.findall(r"[^\W\d_]+", text, flags=re.UNICODE))
    return sum(c.isalpha() for c in text)


def phases(sizes, period=PERIOD):
    sizes = np.asarray(sizes, dtype=float)
    if not np.all(np.isfinite(sizes)) or np.any(sizes <= 0) or period <= 0:
        raise ValueError("Each analyzed segment must contain letters")
    return np.remainder((TAU/period) * np.log(sizes), TAU)


def addresses(rng, draws, n):
    """Simulate a column for each forward address, then each reverse address."""
    key = rng.uniform(0., TAU, size=(draws,2,n))
    return np.concatenate([key[:,0,:(n+1)//2], key[:,1,:n//2][:,::-1]], axis=1)


def shorter(shifts):
    """Lose one segment. Keep the same key and re-index from the nearest end."""
    return np.delete(shifts, shifts.shape[1]//2, axis=1)


def _events(row):
    # All candidate phases are public before applying the random shift.
    angles = np.remainder(row, TAU)
    order = np.argsort(angles, kind="stable")
    unique = []
    for i in order:
        if unique and angles[i] - angles[unique[-1]] < 1e-12:
            unique[-1] = min(i,unique[-1])
        else:
            unique.append(i)
    if len(unique)>1 and angles[unique[0]] + TAU - angles[unique[-1]] < 1e-12:
        first,last = unique[0],unique[-1]
        unique.pop(-1 if first < last else 0)
    if len(unique)==1:
        return []
    out = []
    for i,j in zip(unique, unique[1:] + unique[:1]):
        gap = (angles[j]-angles[i]) % TAU
        out.append((i,j,(angles[i]+.5*gap) % TAU, gap))
    return out


class Sweep:
    """Rotate a common direction and visit only angular Voronoi breakpoints."""

    def __init__(self, phi):
        self.phi = np.asarray(phi, dtype=float)
        self.n, self.k = self.phi.shape
        if not self.n or not self.k or not np.isfinite(self.phi).all():
            raise ValueError("A nonempty finite rectangle is required")
        self.v = np.exp(1j*self.phi)
        self.slices, events = [], []
        for pos, row in enumerate(self.phi):
            start = len(events)
            events.extend((pos,*entry) for entry in _events(row))
            self.slices.append(slice(start,len(events)))
        self.edges = len(events)
        self.floor = 0.
        if not events:
            return
        self.slot, self.left, self.right, midpoint, gap = map(np.array,zip(*events))
        self.midpoint = midpoint
        self.jump = self.v[self.slot,self.right]-self.v[self.slot,self.left]
        # Cauchy perimeter bound for the convex hull of all possible sums.
        self.floor = np.sin(.5*gap).sum()/(self.edges*math.sin(math.pi/self.edges))

    def best(self, shifts):
        trials, n = shifts.shape
        if n!=self.n:
            raise ValueError("Wrong number of key addresses")
        index = np.zeros((trials,n),dtype=np.int64)
        if not self.edges:
            return index
        at = np.arange(trials)
        rotate = np.exp(-1j*shifts)
        angle = np.remainder(self.midpoint[None,:] - shifts[:,self.slot], TAU)
        for pos,s in enumerate(self.slices):
            if s.start < s.stop:
                index[:,pos] = self.left[s.start + np.argmin(angle[:,s], axis=1)]
        initial = (rotate*self.v[np.arange(n),index]).sum(axis=1)
        order = np.argsort(angle, axis=1, kind="stable")
        delta = np.take_along_axis(rotate[:,self.slot]*self.jump,order,axis=1)
        path = np.cumsum(delta, axis=1)
        path[:,1:] = initial[:,None] + path[:,:-1]
        path[:,0] = initial  # first state, without traversing the final repeated vertex
        radius = np.abs(path)
        # Repeated optima (including exact antipodes) take the first visited vertex.
        stop = (radius >= radius.max(axis=1,keepdims=True)-1e-11).argmax(axis=1)
        rank = np.empty_like(order)
        rank[at[:,None],order] = np.arange(self.edges)
        for pos,s in enumerate(self.slices):
            if s.start < s.stop:
                last = np.where(rank[:,s] < stop[:,None],rank[:,s],-1).max(axis=1)
                index[:,pos] = np.where(last < 0, index[:,pos], self.right[order[at,last]])
        return index

    def choose_fixed(self, shifts):
        return np.cos(self.phi[None,:,:] - shifts[:,:,None]).argmax(axis=2)

    def evaluate(self, shifts, index):
        return np.abs((self.v[np.arange(self.n),index]*np.exp(-1j*shifts)).sum(axis=1))


def edited_lower_bound(v):
    """Worst resultant over any one replacement of a unit phasor."""
    remaining = np.abs(v.sum(axis=1,keepdims=True)-v)
    return np.min(np.abs(remaining-1.),axis=1)


def merge_scores(sizes, shifts, period=PERIOD, nearest=True):
    """Exact counts after each adjacent merge, without re-reading all other lengths."""
    old = np.exp(1j*phases(sizes, period))
    rot = np.exp(-1j*(shorter(shifts) if nearest else shifts[:,:-1]))
    left = np.cumsum(old[:,:-1]*rot, axis=1)
    right = np.cumsum(old[:,1:]*rot, axis=1)
    before = np.zeros_like(left)
    before[:,1:] = left[:,:-1]
    merged = np.exp(1j*phases(sizes[:,:-1]+sizes[:,1:],period))*rot
    return np.abs(before + merged + (right[:,-1:] - right))
