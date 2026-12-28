"""Non-overlapping latent intervals with one observation per semantic role."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import rel_entr, xlogy


BETA = 24.
DELTA = .05


def probabilities(similarity, base, beta=BETA):
    s = np.asarray(similarity, dtype=float)
    w = np.asarray(base, dtype=float)
    if (s.ndim != 3 or w.shape != (len(s),) or min(s.shape) < 1
            or not np.isfinite(s).all() or not np.isfinite(w).all() or w.min() <= 0):
        raise ValueError('bad interval scores')
    # Dimensions: interval, role, symbol.
    e = np.exp(beta*(s-s.max(axis=(0, 2), keepdims=True)))
    z = e.sum(axis=2)
    raw = z*w[:, None]
    return raw/raw.sum(axis=0), e/z[:, :, None]


@lru_cache(maxsize=12)
def masks(n):
    states = np.arange(1 << n)
    below = [states[states & (1 << i) == 0] for i in range(n)]
    return [(low, low | (1 << i)) for i, low in enumerate(below)]


@dataclass(frozen=True)
class Posterior:
    mass: float
    assignments: np.ndarray
    symbols: np.ndarray
    tc: float
    entropy_cap: float

    def bound(self, delta=DELTA):
        cap = min(self.tc, self.entropy_cap)
        return min(1., float(np.sqrt(2*cap+self.symbols.shape[0]*delta*delta/4)))


def posterior(spans, weight, scores):
    """Exact marginals and latent total correlation. Returns None if Z=0."""
    intervals = np.asarray(spans)
    original = np.asarray(weight, dtype=float)
    cond = np.asarray(scores, dtype=float)
    if (original.ndim != 2 or cond.ndim != 3 or cond.shape[:2] != original.shape
            or intervals.shape != (len(cond), 2) or len(cond) == 0
            or np.any(intervals[:, 0] >= intervals[:, 1])
            or not np.all(np.isfinite(intervals))
            or not np.all(original >= 0) or not np.all(cond >= 0)
            or not np.allclose(cond.sum(axis=2), 1., atol=1e-10, rtol=0.)
            or not np.allclose(original.sum(axis=0), 1., atol=1e-10, rtol=0.)):
        raise ValueError('invalid placement problem')
    order = np.argsort(intervals[:, 1], kind='stable')
    lo, hi = intervals[order].T
    prev = np.searchsorted(hi, lo, side='right')
    W = original[order]
    t, n = W.shape
    if not 1 <= n <= 16:
        raise ValueError('this small subset DP supports one to sixteen roles')
    planes = masks(n)
    f = np.zeros((t+1, 1 << n))
    f[0, 0] = 1.
    for j in range(t):
        result = f[j+1]
        result[:] = f[j]
        older = f[prev[j]]
        for i, (absent, present) in enumerate(planes):
            result[present] += W[j, i]*older[absent]
    z = float(f[-1, -1])
    if z == 0.:
        return None
    b = np.zeros_like(f)
    b[-1, -1] = 1.
    grad = np.empty_like(W)
    for j in range(t-1, -1, -1):
        next_grad = b[j+1]
        b[j] += next_grad
        earlier, values = b[prev[j]], f[prev[j]]
        for i, (absent, present) in enumerate(planes):
            g = next_grad[present]
            grad[j, i] = g@values[absent]
            earlier[absent] += W[j, i]*g
    assignments = np.empty_like(W)
    assignments[order] = grad*W/z
    if not np.allclose(assignments.sum(axis=0), 1., atol=1.e-9, rtol=0.):
        raise ArithmeticError('unstable posterior')
    symbols = np.einsum('ti,tia->ia', assignments, cond)
    tc = float(-np.log(z)-rel_entr(assignments, original).sum())
    if not np.isfinite(tc) or tc < -1.e-8:
        raise ArithmeticError('invalid total correlation')
    entropy = -xlogy(symbols, symbols).sum(axis=1)
    return Posterior(z, assignments, symbols, max(0., tc),
                     max(0., float(entropy.sum()-entropy.max())))


def free(weight, scores):
    """Independent latent intervals, with the same conditional symbol scores."""
    return np.einsum('ti,tia->ia', weight, scores)


def quantize(p, delta=DELTA):
    x = np.asarray(p, dtype=float)
    if (x.ndim != 2 or not (x > 0).all() or not np.isfinite(x).all()
            or not np.isfinite(delta) or delta <= 0.):
        raise ValueError('quantization requires full support and a positive step')
    return np.rint(np.log(x.max(axis=1, keepdims=True)/x)/delta).astype(np.int64)
