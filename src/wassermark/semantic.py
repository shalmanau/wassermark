"""A watermark for lists whose items may be permuted without changing meaning.

Encode each complete item independently, with no position numbers or headers.
The detector uses only the ordered matrix of sentence embeddings and a direction.
See research/semantic/PROTOCOL.md for the precise random-key null hypothesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import factorial
from operator import index

import numpy as np


@dataclass(frozen=True)
class OrderDetection:
    """An abstention has pvalue=1 and valid=False."""

    pvalue: float
    inversions: int | None
    valid: bool
    sigma_ratio: float
    n: int


def order_key(seed: int, dim: int) -> np.ndarray:
    """Draw a reproducible benchmark direction. Public seeds are for tests only."""
    if dim < 1:
        raise ValueError("dim must be positive")
    return np.random.default_rng(seed).standard_normal(dim)


@lru_cache(maxsize=32)
def _mahonian_cdf(n: int) -> tuple[float, ...]:
    """CDF of inversion counts for uniform permutations, exact integer counts."""
    counts = [1]
    for width in range(2, n + 1):
        next_counts = []
        running = 0
        for d in range(len(counts) + width - 1):
            if d < len(counts):
                running += counts[d]
            if d >= width:
                running -= counts[d - width]
            next_counts.append(running)
        counts = next_counts
    denom = factorial(n)
    cumulative = 0
    table = []
    for count in counts:
        cumulative += count
        table.append(cumulative / denom)
    return tuple(table)


def inversion_pvalue(n: int, inversions: int) -> float:
    """One-sided exact permutation lower tail, rounded to float."""
    n, inversions = index(n), index(inversions)
    if n < 1 or not 0 <= inversions <= n * (n - 1) // 2:
        raise ValueError("inversions must be in [0, n(n-1)/2] for positive n")
    return _mahonian_cdf(n)[inversions]


def _checked(embeddings, g):
    x = np.asarray(embeddings, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] == 0 or g.shape != (x.shape[1],):
        raise ValueError("expected an (items, dimensions) matrix and a matching direction")
    if not np.isfinite(x).all() or not np.isfinite(g).all():
        raise ValueError("inputs must be finite")
    if not np.any(g):
        raise ValueError("direction must be nonzero")
    return x, g


def order_projection(embeddings, g, *, whiten=True, rcond=1e-6):
    """Return (scores or None, singular value ratio) for an ordered item matrix.

    The compact SVD implements (Y Yᵀ)^{†/2} Y = U Vᵀ on rank n-1.
    The minimum singular value here is the smallest *nonstructural* one.
    Thresholds are independent of the key. Near ties also trigger abstention.
    Setting whiten=False gives the centered, non-whitened ablation. Its ranks
    need not be uniform under a Gaussian key for a fixed arbitrary input.
    """
    if not 0 < rcond < 1:
        raise ValueError("rcond must lie in (0, 1)")
    x, g = _checked(embeddings, g)
    n, d = x.shape
    if n < 2:
        return None, 0.0
    centered = x - x.mean(axis=0)
    if whiten:
        if n - 1 > d:
            return None, 0.0
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        floor = np.finfo(float).eps * max(n, d) * np.linalg.norm(x)
        if s[0] <= floor:
            return None, 0.0
        ratio = float(s[n - 2] / s[0])
        if s[n - 2] <= max(rcond * s[0], floor):
            return None, ratio
        scores = u[:, :n - 1] @ (vt[:n - 1] @ g)
    else:
        ratio = float("nan")
        scores = centered @ g
    scale = max(1.0, float(np.max(np.abs(scores))))
    if np.min(np.diff(np.sort(scores))) <= 1e-10 * scale:
        return None, ratio
    return scores, ratio


def watermark_order(embeddings, g, *, whiten=True, rcond=1e-6):
    """Return indices in marked order or the identity permutation on abstention."""
    scores, _ = order_projection(embeddings, g, whiten=whiten, rcond=rcond)
    if scores is None:
        return np.arange(len(embeddings))
    return np.argsort(scores)


def detect_order(embeddings, g, *, whiten=True, rcond=1e-6) -> OrderDetection:
    """Test a pre-specified list, with no prompt, candidate pool or original text."""
    scores, ratio = order_projection(embeddings, g, whiten=whiten, rcond=rcond)
    n = len(embeddings)
    if scores is None:
        return OrderDetection(1.0, None, False, ratio, n)
    i, j = np.triu_indices(n, k=1)
    count = int((scores[i] > scores[j]).sum())
    return OrderDetection(inversion_pvalue(n, count), count, True, ratio, n)


def positional_z(embeddings, g) -> float:
    """Unit-normalized linear trend statistic under an independent Gaussian key.

    Sorting raw projections maximizes the numerator. The denominator depends on
    that order. This statistic is an ablation, not the inversion detector.
    """
    x, g = _checked(embeddings, g)
    n = len(x)
    w = np.arange(n) - (n - 1) / 2
    contrast = w @ x
    denom = np.linalg.norm(contrast)
    return float((contrast @ g) / denom) if denom > 1e-12 else 0.0
