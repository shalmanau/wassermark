"""B3 conditional score and independent baseline calibrations."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import gammainc, gammaincc
from scipy.stats import binom

EDGES = 1 - np.exp2(-np.arange(1, 9))
BOUNDARIES = np.r_[0., EDGES, 1.]
MASS = np.diff(BOUNDARIES)
NODES, PRIOR = np.polynomial.legendre.leggauss(16)
NODES = (NODES + 1)/2
PRIOR = PRIOR / 2
LIDELTA = (.1, .3)
THRESHOLDS = (1/math.e, .9, .99)
READERS = ("full", "flat", "reach", "frequency")
BASELINES = ("ars", "log", "threshold_e", "threshold_90", "threshold_99", "li10", "li30")
METHODS = READERS + BASELINES


def scores(r, p, method):
    """Integer score for all canonical positions and all nine pivot bins."""
    if method not in READERS or len(p) != len(r):
        raise ValueError("invalid score configuration")
    mix = (r if method in ("full", "reach") else np.ones_like(r)) / 2
    lower = np.clip(p if method in ("full", "frequency") else np.zeros_like(p), 1/64, 1.)
    rate = np.exp((-np.log(lower))[:, None] * NODES)
    cdf = np.power(BOUNDARIES[None, None, :], rate[..., None])
    active = np.einsum("njb,j->nb", np.diff(cdf, axis=-1), PRIOR)
    likelihood = 1 + mix[:, None]*(active/MASS-1)
    if np.min(likelihood) < .5-1e-12 or not np.isfinite(likelihood).all():
        raise ValueError("invalid mixture")
    table = np.rint(8*np.log(likelihood)).astype(int)
    return table - table.min(axis=1, keepdims=True)


def null_law(table):
    p = np.ones(1)
    for row in table:
        p = np.convolve(p, np.bincount(row, weights=MASS))
    return p


@dataclass
class Pivotal:
    table: np.ndarray
    tail: np.ndarray

    @classmethod
    def from_table(cls, table):
        if table.ndim != 2 or not (1 <= len(table) <= 4096) or table.max() > 64:
            raise ValueError("invalid integer table")
        law = null_law(table)
        # All coefficients are nonnegative dyadics, exact in a single factor.
        # Each path has <= 130n operations in convolution and <= 64n tail additions.
        # Add an absolute error guard for binary64 roundoff and underflow.
        eps = 256 * len(table) * np.finfo(float).eps
        tail = law[::-1].cumsum()[::-1]
        if abs(tail[0]-1.) > eps:
            raise ArithmeticError("unexpected loss of mass")
        return cls(table, np.minimum(1., tail+eps))

    def statistic(self, u):
        bins = np.searchsorted(EDGES, u, side="right")
        return self.table[np.arange(len(self.table)), bins].sum(axis=-1)

    def pvalues(self, u):
        return self.tail[self.statistic(u)]


def li_values(u, delta):
    logu = np.log(u)
    ratio = delta/(1-delta)
    return np.logaddexp(ratio*logu, logu/ratio)


def midpoint(rng, size):
    return (rng.integers(1 << 52, size=size, dtype=np.uint64).astype(float)+.5)*2.**-52


def li_reference(lengths, size=19999):
    """Simulate shared null paths. The number of observations is fixed, no optional stopping."""
    nset = set(lengths)
    if min(nset) <= 0 or max(nset) > 4096:
        raise ValueError("unexpected response length")
    rng = np.random.default_rng(70131)
    out = {}
    total = np.zeros((2, size))
    for k in range(1, max(nset)+1):
        u = midpoint(rng, size)
        for j, d in enumerate(LIDELTA):
            total[j] += li_values(u, d)
        if k in nset:
            out[k] = np.sort(total, axis=1)
    return out


def controls(u, reference):
    """One or two candidate directions, one conservative upper-tail p per direction."""
    n = u.shape[-1]
    # The lower endpoint in its own 52-bit bin is dominated by a continuous uniform.
    # Thus right-tail probabilities computed using this endpoint are conservative.
    low = np.maximum(0., u - 2.**-53)
    with np.errstate(divide="ignore"):
        positive = -np.log1p(-low).sum(axis=-1)
        negative = -np.log(low).sum(axis=-1)
    parts = [gammaincc(n, positive), gammainc(n, negative)]
    for cutoff in THRESHOLDS:
        count = np.sum(low >= cutoff, axis=-1)
        parts.append(binom.sf(count-1, n, 1-cutoff))
    for d, ref in zip(LIDELTA, reference[n], strict=True):
        # Match the order of summation in li_reference exactly.
        stat = li_values(u, d).cumsum(axis=-1)[..., -1]
        higher = len(ref) - np.searchsorted(ref, stat, side="left")
        parts.append((1+higher) / (1+len(ref)))
    return dict(zip(BASELINES, parts, strict=True))


def decide(values, alpha):
    """Return bit 0/1, -1 if undetected, -2 if ambiguous. One-sided hits use code 1."""
    v = np.asarray(values)
    if not (1 <= len(v) <= 2 and np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()):
        raise ValueError("invalid p-values")
    if len(v) * v.min() > alpha:
        return -1
    if len(v) == 1:
        return 1
    if v[0] == v[1]:
        return -2
    return int(np.argmin(v))
