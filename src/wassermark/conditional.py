"""Fixed-key H8 tests when the unmarked service uses uniform random order.

These tests do NOT apply to an arbitrary authored, sorted, or edited order.
Exact tests condition on the unordered items and fixed key. The Monte Carlo
guarantee also averages over independent reference draws. Numerical ties count
against rejection. The observed list is included in the Monte Carlo rank.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import chain, combinations, permutations
from math import factorial
from operator import index

import numpy as np
from scipy.special import ndtr

from .fractional import position_map, represent


@dataclass(frozen=True)
class Rank:
    """Bounds on the final add-one p-value if sampling ended early.

    pvalue is always conservative. An early result determines every decision
    at or below the requested maximum alpha, without a point estimate.
    """

    exceedances: int
    used: int
    draws: int

    @property
    def complete(self):
        return self.used == self.draws

    @property
    def lower(self):
        return (1 + self.exceedances) / (self.draws + 1)

    @property
    def pvalue(self):
        return (1 + self.exceedances + self.draws - self.used) / (self.draws + 1)


def _check_orders(orders, m):
    order = np.asarray(orders)
    if order.ndim != 2 or order.shape[1] != m or order.dtype.kind not in "iu":
        raise ValueError("need a batch of integer permutations")
    if not np.all(np.sort(order, axis=1) == np.arange(m)):
        raise ValueError("one row must be used exactly once in each permutation")
    return order


def _sums(cost, orders, start):
    """Fixed summation order shared by MC, observed, and exact enumeration."""
    result = np.zeros(orders.shape[:-1])
    for j in range(orders.shape[-1]):
        result += cost[start + j, orders[..., j]]
    return result


@lru_cache(maxsize=3)
def _full(m):
    if not 2 <= m <= 9:
        raise ValueError("full enumeration only supports 2 to 9 items")
    flat = np.fromiter(
        chain.from_iterable(permutations(range(m))), dtype=np.int16, count=factorial(m) * m
    )
    out = flat.reshape(-1, m)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=3)
def _halves(m):
    if not 2 <= m <= 12:
        raise ValueError("exact U tests support 2 to 12 items")
    cut = m // 2
    first = np.array(list(combinations(range(m), cut)), dtype=np.int16)
    last = np.array([sorted(set(range(m)).difference(row)) for row in first], dtype=np.int16)
    parts = []
    for subset in (first, last):
        orders = np.array(list(permutations(range(subset.shape[1]))), dtype=np.int16)
        part = subset[:, orders]
        part.setflags(write=False)
        parts.append(part)
    return tuple(parts)


def _exact_linear(cost, scale, threshold):
    """Count complete assignments by comparing paired half sums.

    Binary search compares the actual normalized sum, so it avoids rounding
    problems at a boundary caused by subtracting one summand from the target.
    """
    left, right = _halves(len(cost))
    a = _sums(cost, left, 0)
    b = np.sort(_sums(cost, right, left.shape[-1]), axis=1)
    all_hit = (a + b[:, :1]) / scale >= threshold
    none_hit = (a + b[:, -1:]) / scale < threshold
    count = int(all_hit.sum()) * b.shape[1]
    row, col = np.nonzero(~(all_hit | none_hit))
    if not len(row):
        return count
    tail = a[row, col]
    # The first element is a miss and the last is a hit on these rows.
    lo = np.zeros(len(row), dtype=np.int32)
    hi = np.full(len(row), b.shape[1] - 1, dtype=np.int32)
    while np.any(hi - lo > 1):
        mid = (hi + lo) // 2
        hit = (tail + b[row, mid]) / scale >= threshold
        hi = np.where(hit, mid, hi)
        lo = np.where(hit, lo, mid)
    return count + int((b.shape[1] - hi).sum())


def _orders(rng, n, m):
    return rng.permuted(np.broadcast_to(np.arange(m), (n, m)), axis=1)


@dataclass(frozen=True)
class Conditional:
    """Permutation scoring table in a canonical order of the input rows.

    The default observation is the actual input order. Public methods taking
    explicit permutations use indices in the canonical table. The canonical
    order is only for consistent floating-point calculations across reorderings.
    """

    observed: np.ndarray
    geometry: str
    cost: np.ndarray
    scale: float
    gram: np.ndarray
    left: np.ndarray
    right: np.ndarray
    weights: np.ndarray
    centered: np.ndarray
    basis: np.ndarray

    @property
    def m(self):
        return len(self.observed)

    @property
    def variance_numerator(self):
        return float(np.sum(self.cost * self.cost) / (self.m - 1))

    def _both(self, orders):
        cut = self.m // 2
        numerator = _sums(self.cost, orders[:, :cut], 0) + _sums(self.cost, orders[:, cut:], cut)
        if self.geometry == "U":
            return numerator, numerator / self.scale
        # ||L^T Pi B_centered||^2. The diagonal is constant since ||L_i||=1.
        sq = np.full(len(orders), self.scale ** 2)
        for i, j, weight in zip(self.left, self.right, self.weights, strict=True):
            sq += weight * self.gram[orders[:, i], orders[:, j]]
        # Cancellation in a nearly degenerate Gram expression must not
        # produce an artificial large z. Use the original factors there.
        unstable = np.flatnonzero(sq <= self.scale ** 2 * 1e-10)
        for start in range(0, len(unstable), 32):
            idx = unstable[start:start + 32]
            direct = self.basis.T @ self.centered[orders[idx]]
            sq[idx] = np.sum(direct * direct, axis=(1, 2))
        scale = np.sqrt(sq)
        z = np.full_like(numerator, -np.inf)
        np.divide(numerator, scale, where=scale > 1e-12, out=z)
        return numerator, z

    def scores(self, orders):
        """Return full H8 scores on the requested batch of permutations."""
        return self._both(_check_orders(orders, self.m))[1]

    def _one(self, order):
        return self.observed if order is None else _check_orders(np.asarray(order)[None], self.m)[0]

    def score(self, order=None):
        return float(self._both(self._one(order)[None])[1][0])

    def gaussian_p(self, order=None):
        """Gaussian approximation using exact conditional numerator moments.

        In U this is also the z-score for the full statistic. In R it tests
        a different score with no order-dependent denominator. No exact level
        guarantee is claimed for a Gaussian approximation to a discrete law.
        """
        numerator, z = self._both(self._one(order)[None])
        v = self.variance_numerator
        if not np.isfinite(z[0]) or v <= 0.0:
            return 1.0
        return float(ndtr(-numerator[0] / np.sqrt(v)))

    def cutoff(self, order=None):
        """Include numerical near-ties conservatively in upper-tail counts."""
        z = self.score(order)
        return z - 128 * self.m * np.finfo(float).eps * max(1.0, abs(z)) if np.isfinite(z) else -np.inf

    def exact_p(self, order=None):
        """Exhaustive upper-tail rank on the full permutation group.

        The floating-point tie tolerance can only increase the counted rank.
        U uses two half tables (m<=12), R full enumeration (m<=9).
        """
        threshold = self.cutoff(order)
        if not np.isfinite(threshold):
            return 1.0
        if self.geometry == "U":
            count = _exact_linear(self.cost, self.scale, threshold)
        else:
            group = _full(self.m)
            count = sum(
                int((self._both(group[i:i + 4096])[1] >= threshold).sum())
                for i in range(0, len(group), 4096)
            )
        if not 1 <= count <= factorial(self.m):
            raise ArithmeticError("the observed order must be among the counted assignments")
        return count / factorial(self.m)

    def simulate(self, seed=None, *, draws=9999):
        """Return numerators and full scores for independent uniform orders."""
        n = index(draws)
        if n < 1:
            raise ValueError("draws must be positive")
        return self._both(_orders(np.random.default_rng(seed), n, self.m))

    def monte_carlo(self, order=None, *, seed=None, draws=9999, early=False, alpha=0.01):
        """Valid add-one test, optionally stopping when rejection is impossible.

        Use a fresh independent reference draw at each test. A seed is accepted
        for reproducibility. Never derive it from a sought result or repeat a
        draw to improve an individual p-value.
        """
        n = index(draws)
        if n < 1 or not 0 < alpha < 1:
            raise ValueError("need positive draws and 0 < alpha < 1")
        threshold = self.cutoff(order)
        if not np.isfinite(threshold):
            return Rank(n, n, n)
        permitted = int(Fraction(str(alpha)) * (n + 1))
        rng = np.random.default_rng(seed)
        used = count = 0
        while used < n:
            size = min(256, n - used) if early else n
            z = self._both(_orders(rng, size, self.m))[1]
            count += int(np.count_nonzero(z >= threshold))
            used += size
            if early and count >= permitted:
                break
        return Rank(count, used, n)


def prepare(x, key, *, geometry="U", shape="linear"):
    """Build a conditional scoring table for one fixed H8 key or abstain.

    Returns None on the same rank or zero-vector failures as H8.
    """
    raw = np.asarray(x, dtype=np.float64)
    g = np.asarray(key, dtype=np.float64)
    if raw.ndim != 2 or len(raw) < 2 or not raw.shape[1] or not np.isfinite(raw).all():
        raise ValueError("need at least two finite item vectors")
    if g.ndim != 2 or len(g) < 2 or g.shape[1] != raw.shape[1] or not np.isfinite(g).all():
        raise ValueError("need at least two directions matching the item dimension")
    idx = np.array(sorted(range(len(raw)), key=lambda i: raw[i].tobytes()))
    rows = represent(raw[idx], geometry)
    if rows is None:
        return None
    basis = position_map(len(rows), len(g), shape)
    c = basis - basis.mean(axis=0)
    centered = rows - rows.mean(axis=0)
    cost = c @ (g @ centered.T)
    if geometry == "U":
        scale = float(np.linalg.norm(c))
    else:
        scale = float(np.linalg.norm(centered))
    if scale * (np.sqrt(len(rows)) if geometry == "R" else 1.0) <= 1e-12:
        return None
    gram = centered @ centered.T
    adjacency = basis @ basis.T
    left, right = np.nonzero(np.triu(adjacency, 1))
    return Conditional(
        idx.argsort(), geometry, cost, scale, gram, left, right,
        2 * adjacency[left, right], centered, basis,
    )
