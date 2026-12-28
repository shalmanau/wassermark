"""H5e linear detection after order-preserving deletions of original IDs.

Use projected W scores in observed order, with row norms one. Inputs must
come from an accepted full-rank transform. Invalid inputs are abstentions
handled by the caller. See research/linear/THEORY.md for assumptions.
"""

from __future__ import annotations

from functools import lru_cache
import math
from operator import index

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linear_sum_assignment
from scipy.special import log_ndtr, ndtr, ndtri, ndtri_exp

from .smooth import smooth_covariance, smooth_root

DRAW_COUNT = 32768
MOMENT_SEED = 719023


@lru_cache(maxsize=64)
def slot_probabilities(m, n):
    """P[t,j] = chance that survivor t came from slot j; zero-based indices."""
    m, n = index(m), index(n)
    if not 2 <= m <= n:
        raise ValueError("the survivor count must satisfy 2 <= m <= n")
    denom = math.comb(n, m)
    matrix = np.zeros((m, n), dtype=np.float64)
    for t in range(m):
        for j in range(t, t + n - m + 1):
            matrix[t, j] = math.comb(j, t) * math.comb(n - 1 - j, m - 1 - t) / denom
    matrix.setflags(write=False)
    return matrix


def _validate_profile(profile):
    if profile not in ("iid", "ma1"):
        raise ValueError("profile must be 'iid' or 'ma1'")


def matched_samples(n, profile, *, draws=DRAW_COUNT, seed=MOMENT_SEED, chunk=512):
    """Batches of M.T @ S for the W assignment. No text or test keys used."""
    n, draws, seed, chunk = map(index, (n, draws, seed, chunk))
    _validate_profile(profile)
    if n < 2 or draws < 1 or chunk < 1:
        raise ValueError("invalid calibration sizes")
    rng = np.random.default_rng([seed, n])
    root = smooth_root(n, profile)
    for start in range(0, draws, chunk):
        z = rng.standard_normal((min(chunk, draws - start), n, n))
        tables = ((z - z.mean(axis=1, keepdims=True)) / math.sqrt(1 - 1 / n)) @ root
        out = np.empty_like(tables)
        for i, table in enumerate(tables):
            rows, cols = linear_sum_assignment(table, maximize=True)
            out[i, cols] = table[rows]
        yield out


@lru_cache(maxsize=16)
def estimate_moment(n, profile="ma1", *, draws=DRAW_COUNT, seed=MOMENT_SEED):
    """Estimate D externally. The default iid scoring path needs no simulation."""
    total = np.zeros((n, n))
    for batch in matched_samples(n, profile, draws=draws, seed=seed):
        total += batch.sum(axis=0)
    # Both profiles have the same covariance upon time reversal.
    result = (total + total[::-1, ::-1]) / (2 * draws)
    result.setflags(write=False)
    return result


def normalize_weights(matrix, covariance):
    """Center columns, then impose unit variance under the given W null."""
    v = np.asarray(matrix, dtype=np.float64)
    c = np.asarray(covariance, dtype=np.float64)
    if v.ndim != 2 or v.shape[0] < 2 or c.shape != (v.shape[1], v.shape[1]):
        raise ValueError("need a weight matrix and compatible covariance")
    v = v - v.mean(axis=0)
    variance = float(((v @ c) * v).sum()) / (1 - 1 / len(v))
    if not math.isfinite(variance) or variance <= 0:
        raise ValueError("degenerate weight matrix")
    return v / math.sqrt(variance)


def weights_from_moment(m, profile, moment):
    """General matched filter for a user-supplied independent estimate of D."""
    _validate_profile(profile)
    d = np.asarray(moment, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or not np.isfinite(d).all():
        raise ValueError("expected a finite square moment matrix")
    p = slot_probabilities(m, len(d))
    c = smooth_covariance(len(d), profile)
    return normalize_weights(np.linalg.solve(c, (p @ d).T).T, c)


@lru_cache(maxsize=64)
def weights(m, n, profile="iid"):
    """Reusable weights. MA(1) fits one text-independent moment per n."""
    _validate_profile(profile)
    p = slot_probabilities(m, n)
    if profile == "iid":
        v = normalize_weights(p, np.eye(n))
    else:
        v = weights_from_moment(m, profile, estimate_moment(n, profile))
    v.setflags(write=False)
    return v


def score(scores, profile="iid"):
    """Higher is stronger. Accept shape (..., observed_items, original_slots).

    Null distribution N(0,1) under an independent Gaussian key, conditional
    on fixed full-rank W text and on the precomputed weights. The MA(1)
    profile expects W projections onto the already correlated directions.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim < 2 or not s.size or not np.isfinite(s).all():
        raise ValueError("need finite nonempty matrices")
    v = weights(*s.shape[-2:], profile)
    return np.einsum("...ij,ij->...", s, v)


def power_upper(m, alpha, transfer):
    """Borell bound for isotropic Gaussian table noise, not arbitrary edits.

    Only the ordering of m fixed rows can change, and the detector sees just
    the noisy table. The key must be independent Gaussian under the null.
    Integrate over a uniform quantile conditional on being in the top 1/m!.
    """
    m = index(m)
    a, rho = float(alpha), float(transfer)
    if m < 2 or not 0 < a < 1 or not 0 <= rho <= 1:
        raise ValueError("need m >= 2, 0 < alpha < 1 and 0 <= transfer <= 1")
    if rho == 0:
        return a
    log_size = math.lgamma(m + 1)
    if rho == 1:
        return math.exp(min(0.0, log_size + math.log(a)))
    threshold = -ndtri(a)
    sigma = math.sqrt((1 - rho) * (1 + rho))

    def integrand(u):
        x = -ndtri_exp(math.log(u) - log_size)
        return ndtr((rho * x - threshold) / sigma)

    crossing = math.exp(min(0.0, log_size + float(log_ndtr(-threshold / rho))))
    points = [crossing] if 0 < crossing < 1 else None
    value, _ = quad(integrand, 0.0, 1.0, epsabs=1e-12, epsrel=1e-10, points=points)
    return float(value)
