"""One-step S50 signal optimization, without the model or any secret key."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


LEVELS = (18, 35)
DELTA = np.asarray([(7./8.)**b for b in LEVELS])
A = -np.log1p(-DELTA)


def local_signal(x, a=A):
    """Pr(win and U >= exp(-a)) for each fresh cell x and each cutoff a."""
    x = np.asarray(x, dtype=float)
    a = np.asarray(a, dtype=float)[..., None]
    return -x*np.expm1(-a/np.where(x>0., x, 1.))


def excess(x):
    return local_signal(x).sum(axis=-1) - DELTA*math.fsum(x)


def fill(p, lo, hi):
    """Equalize masses in a box; preserve the sum of an initial feasible point."""
    if len(p) != len(lo) or len(p) != len(hi) or not np.all((0 <= lo) & (lo <= p) & (p <= hi)):
        raise ValueError('infeasible mass bounds')
    if len(p) < 2:
        return p.copy()
    # Integrate the derivative of sum_i clip(h, lo_i, hi_i) between breakpoints.
    t = np.r_[lo, hi]
    order = t.argsort(kind='stable')
    b = t[order]
    slope = np.cumsum(np.where(order < len(p), 1, -1))[:-1]
    area = np.diff(b) * slope
    target = math.fsum(p-lo)
    if target <= 0:
        return lo.copy()
    cumulative = np.cumsum(area)
    j = int(cumulative.searchsorted(target))
    if j >= len(slope):
        out = hi.copy()
    else:
        if slope[j] <= 0:
            raise ArithmeticError('zero slope before target')
        y = cumulative[j-1] if j else 0.
        h = b[j] + (target-y)/slope[j]
        out = np.clip(h, lo, hi)
    if abs(math.fsum(p-out)) > 1e-12:
        raise ArithmeticError('mass drift in clipping')
    return out


@dataclass(frozen=True)
class Box:
    """Cells include frozen aliases. index has one entry for each mutable ID."""
    p: np.ndarray
    low: np.ndarray
    high: np.ndarray
    index: np.ndarray
    moving: np.ndarray
    lower_id: np.ndarray
    upper_id: np.ndarray
    cell_ids: np.ndarray

    @classmethod
    def from_rows(cls,cold,warm,labels,editable,*,unbounded=False):
        if not np.all(labels[editable] > 0):
            raise ValueError('background cannot be edited')
        cells,index = np.unique(labels[editable], return_inverse=True)
        index = index.reshape(-1)
        p = np.bincount(labels,weights=cold)[cells]
        moving = cold[editable]
        if unbounded:
            lower = np.zeros_like(moving)
            upper = np.full_like(moving, math.fsum(moving))
        else:
            lower = np.minimum(moving, warm[editable])
            upper = np.maximum(moving, warm[editable])
        low = np.maximum(0.,p - np.bincount(index,weights=moving-lower))
        spare = np.bincount(index,weights=upper-moving)
        if unbounded:
            # One cell may absorb the entire movable mass, not one copy per ID.
            spare = np.maximum(0., math.fsum(moving)-np.bincount(index,weights=moving))
        return cls(p,low,p+spare,index,moving,lower,upper,cells)

    def lift(self,x):
        """Realize event targets by changing only the designated IDs."""
        delta = x - self.p
        room = np.where(delta[self.index] > 0., self.upper_id - self.moving,
                        self.moving - self.lower_id)
        scale = np.bincount(self.index,weights=room)[self.index]
        move = np.divide(delta[self.index],scale,out=np.zeros_like(room),where=scale>0)
        new = np.clip(self.moving+room*move,self.lower_id,self.upper_id)
        actual = np.bincount(self.index,weights=new-self.moving)
        if np.max(np.abs(actual-delta),initial=0.)>1e-12:
            raise ArithmeticError("target unreachable")
        return new

    def best(self):
        return fill(self.p, self.low, self.high)

    def max_gain(self, prior, peak=None):
        """Bound any attainable extra H hits, including residual clocks."""
        if len(self.p)<2:
            return np.zeros_like(A)
        s = np.asarray(prior, dtype=float)
        if len(s)!=len(self.p) or np.any(s < 0):
            raise ValueError("invalid exposure")
        old = local_signal(self.p)
        chord = np.maximum(0.,1.-s/A[:,None])
        if peak is not None:
            u = np.asarray(peak,dtype=float)
            if np.any((u>s)|(u<0)|((s>0)&(u==0))):
                raise ValueError("invalid maximum exposure")
            d = np.maximum(0., A[:,None]-s+u)
            keep = (d + u*np.expm1(-d/np.where(u>0,u,1.)))/A[:,None]
            chord = np.maximum(chord, np.minimum(1.,keep))
        tv_bound = min(math.fsum(self.p-self.low),math.fsum(self.high-self.p))
        rise = (local_signal(self.high)-old).sum(axis=1)
        upper = (local_signal(self.best())-old*chord).sum(axis=1)
        return np.maximum(0.,np.minimum(np.minimum(tv_bound,rise),upper))


def distribution(logits,temperature):
    z = np.asarray(logits,dtype=float)
    if not np.all(np.isfinite(z)) or not 0 < temperature <= 1:
        raise ValueError("bad logits or temperature")
    w = np.exp((z-z.max())/temperature)
    if np.any(w==0.):
        raise ArithmeticError("support changed")
    return w/w.sum()


def edt(logits):
    """EDT eq. 7 under the prespecified top-64 truncation and 0.50 floor."""
    p = distribution(logits,1.)
    h = -float(p @ np.log(p))
    return max(.5, .75*.8**(.1/h)) if h>0 else .5
