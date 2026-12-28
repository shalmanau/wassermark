"""H4.4. Choose one variant per unit and an order with a strong linear trend.

Candidates have shape [n, k, d]. Every source is required once and only once.
All input rows must be L2-normalized public features, without positions or IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr, ndtri

from wassermark.assignment import assign_items, detect_items, null_table, slot_scores
from wassermark.dispersion import analytic_pvalue, select
from wassermark.semantic import detect_order, inversion_pvalue, order_projection, watermark_order

METHODS = (
    "trend", "raw", "initial", "inversions", "h1", "position", "h4_h1", "field_joint",
)
SECONDARY = ("gaps", "initial_inversions", "raw_inversions", "h5")
ALL = METHODS + SECONDARY


@dataclass(frozen=True)
class Mark:
    variants: np.ndarray  # row-indexed, not position-indexed
    order: np.ndarray  # output position -> source row

    def apply(self, pool):
        return pool[self.order, self.variants[self.order]]


def direction(seed, n, d, method):
    if method not in ALL:
        raise ValueError(f"unknown method {method}")
    rng = np.random.default_rng(seed)
    if method in ("position", "h5"):
        return rng.standard_normal((n, d))
    g = rng.standard_normal(d)
    if method == "h4_h1":
        return g, np.random.default_rng(seed + 100000).standard_normal(d)
    return g


@lru_cache(maxsize=32)
def weights(n):
    if n < 2:
        raise ValueError("the trend requires at least two rows")
    w = ndtri((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    w -= w.mean()
    w /= np.linalg.norm(w)
    w.setflags(write=False)
    return w


def _assignment(a):
    rows, slots = linear_sum_assignment(a, maximize=True)
    order = np.empty(len(rows), dtype=int)
    order[slots] = rows
    return order


def initialize(x, key, *, position=False):
    """Maximize the unnormalized numerator over variants and permutations."""
    if position:
        g = key - key.mean(axis=0)
        scores = x @ g.T
    else:
        scores = (x @ key)[:, :, None] * weights(len(x))
    order = _assignment(scores.max(axis=1))
    variants = np.empty(len(x), dtype=int)
    variants[order] = scores.argmax(axis=1)[order, np.arange(len(order))]
    return Mark(variants, order)


def _linear(x, g, *, raw=False):
    if raw:
        contrast = weights(len(x)) @ x
        size = np.linalg.norm(contrast)
        if size <= 1e-12:
            return None
        return float(contrast @ g / size)
    z, _ = order_projection(x, g)
    return None if z is None else float(weights(len(x)) @ z)


def expected_inversions(z, sigma=0.5):
    """Expected number of reversed pairs under independent Gaussian errors."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all() or not sigma > 0:
        raise ValueError("expected finite scores and positive noise scale")
    i, j = np.triu_indices(len(z), k=1)
    return float(ndtr(-np.abs(z[i] - z[j]) / (np.sqrt(2) * sigma)).sum())


def _best_order(x, key, method):
    if method == "h5":
        scores = slot_scores(x, key)
        if scores is None:
            return np.arange(len(x)), -np.inf
        order = _assignment(scores)
        return order, float(scores[order, np.arange(len(x))].sum())
    if method == "position":
        y = x - x.mean(axis=0)
        size = np.linalg.norm(y)
        if size <= 1e-12:
            return np.arange(len(x)), -np.inf
        scores = y @ key.T
        order = _assignment(scores)
        return order, float(scores[order, np.arange(len(x))].sum() / size)
    if method == "raw":
        order = np.argsort(x @ key, kind="stable")
        value = _linear(x[order], key, raw=True)
        return order, -np.inf if value is None else value
    z, _ = order_projection(x, key)
    if z is None:
        return np.arange(len(x)), -np.inf
    order = np.argsort(z)
    if method == "gaps":
        return order, -expected_inversions(z)
    return order, float(weights(len(x)) @ z[order])


def encode(candidates, key, method="trend"):
    x = np.asarray(candidates, dtype=np.float64)
    if x.ndim != 3 or not x.size or x.shape[0] < 2 or not np.isfinite(x).all():
        raise ValueError("expected finite [n, k, d] candidates with n >= 2")
    if method not in ALL:
        raise ValueError(f"unknown method {method}")
    n, k, _ = x.shape
    ids = np.arange(n)
    if method == "field_joint":
        return Mark(select(x, key, method), ids)
    if method == "initial_inversions":
        return encode(x, key, "initial")
    if method == "raw_inversions":
        variants = encode(x, key, "raw").variants
        return Mark(variants, watermark_order(x[ids, variants], key))
    if method == "h1":
        return Mark(np.zeros(n, dtype=int), watermark_order(x[:, 0], key))
    if method == "h4_h1":
        order_key, energy_key = key
        variants = select(x, energy_key, "dispersion")
        return Mark(variants, watermark_order(x[ids, variants], order_key))
    variants = initialize(x, key, position=method in ("position", "h5")).variants.copy()
    rows = x[ids, variants].copy()
    order, best = _best_order(rows, key, method)
    if method == "initial":
        return Mark(variants, order)
    for i, group in enumerate(x):
        previous = variants[i]
        for j in range(k):
            if j == previous:
                continue
            rows[i] = group[j]
            permutation, value = _best_order(rows, key, method)
            if value > best + 1e-12:
                variants[i] = j
                order, best = permutation, value
        rows[i] = group[variants[i]]
    if method == "h5":
        # Match H5's ambiguity/abstention convention on the final candidate set.
        order = assign_items(rows, key)
        if order is None:
            return Mark(np.zeros(n, dtype=int), ids)
    return Mark(variants, order)


@lru_cache(maxsize=32)
def _inversion_distribution(n):
    f = np.array([inversion_pvalue(n, d) for d in range(n * (n - 1) // 2 + 1)])
    return f, np.diff(f, prepend=0.0)


def combined_pvalue(n, inversion_p, energy_p):
    """Exact CDF of U times a discrete inversion p, with independent U uniform."""
    f, masses = _inversion_distribution(n)
    product = inversion_p * energy_p
    # Inversion probabilities below double-precision range have zero mass.
    ratios = np.divide(product, f, out=np.ones_like(f), where=f > 0)
    return min(1.0, float(masses @ np.minimum(1.0, ratios)))


@lru_cache(maxsize=4)
def _h5_reference(m, n):
    return null_table(m, n, draws=19999, seed=37001)


def detect(embeddings, key, method="trend"):
    """Return (p-value, valid). Only the ordered output and key are observed."""
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite [n, d] embeddings")
    if method not in ALL:
        raise ValueError(f"unknown method {method}")
    if len(x) < 2:
        return 1.0, False
    if method == "field_joint":
        return analytic_pvalue(x, key, method), True
    if method == "h5":
        result = detect_items(
            x, key, mode="simulated", reference=_h5_reference(len(x), len(key))
        )
        return result.pvalue, result.valid
    if method in ("h1", "inversions", "h4_h1", "gaps", "initial_inversions", "raw_inversions"):
        g = key[0] if method == "h4_h1" else key
        result = detect_order(x, g)
        if not result.valid:
            return 1.0, False
        if method != "h4_h1":
            return result.pvalue, True
        p = analytic_pvalue(x, key[1], "dispersion")
        return combined_pvalue(len(x), result.pvalue, p), True
    if method == "position":
        y = x - x.mean(axis=0)
        size = np.linalg.norm(y)
        if size <= 1e-12:
            return 1.0, False
        z = np.sum(y * key[:len(x)]) / size
    else:
        z = _linear(x, key, raw=method == "raw")
        if z is None:
            return 1.0, False
    return float(ndtr(-z)), True
