"""H5b. Correlated slot directions for unordered collections of fixed items.

Use assign_items and slot_scores from wassermark.assignment with whiten=True.
The independent-column null table from H5a is not valid for these kernels.
"""

from __future__ import annotations

from functools import lru_cache
import math
from operator import index

import numpy as np
from scipy.special import logsumexp

from .assignment import Plan, slot_key


PROFILES = ("iid", "ma1", "step75", "step")


def _theta(profile):
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    return {"step": 1.0, "step75": 0.75}.get(profile, 0.0)


def smooth_covariance(n, profile):
    """Desired slot covariance. The step kernel is a Gram matrix of signs."""
    if index(n) < 2:
        raise ValueError("need at least two slots")
    theta = _theta(profile)
    ids = np.arange(n)
    distance = np.abs(ids[:, None] - ids)
    if profile == "ma1":
        return np.eye(n) + 0.5 * (distance == 1)
    return (1 - theta) * np.eye(n) + theta * (1 - 2 * distance / (n - 1))


def smooth_root(n, profile):
    """Symmetric positive-semidefinite square root, including the singular case."""
    w, q = np.linalg.eigh(smooth_covariance(n, profile))
    if w.min() < -1e-10:
        raise ArithmeticError("non-PSD covariance")
    w[np.abs(w) < 1e-12] = 0.0
    return (q * np.sqrt(w)) @ q.T


def smooth_key(seed, slots, dim, profile):
    """Correlate the same iid benchmark directions used by H5a."""
    return smooth_root(slots, profile) @ slot_key(seed, slots, dim)


@lru_cache(maxsize=64)
def _offsets(m, n, profile, plan):
    """Non-data-dependent path corrections and normalizers."""
    theta = _theta(profile)
    lengths, priors = plan.mixture(m, n)
    settings = []
    tau2 = plan.tau**2
    bonus = tau2 / (2 * (m - 1)) if profile == "ma1" else 0.0
    for length, log_prior in zip(lengths, priors, strict=True):
        k = int(length)
        # The index of the r-th selected column can only be r,...,r+n-k
        # (zero-based). This truncation eliminates paths too short to finish.
        ranks = np.arange(k)[:, None]
        positions = ranks + np.arange(n - k + 1) - (n - 1) / 2
        adjustment = -2 * tau2 * theta * (2 * ranks - k + 1) * positions / (
            (m - 1) * (n - 1)
        )
        offset = (
            log_prior - math.log(math.comb(m, k) * math.comb(n, k))
            + tau2 * theta * k * (k - 1) / (2 * (m - 1))
        )
        settings.append((k, adjustment, offset))
    return bonus, settings


def smooth_log(scores, profile, plan=Plan()):
    """Log of the mixture of variance-adjusted monotone matching e-values.

    Input shape (..., observed_items, original_slots). For k matched pairs,
    DP state (i,j) at rank r stores paths ending at row i+r, slot j+r.
    Thus all paths have distinct increasing rows and slots, and each occurs once.
    Time per length is O(k * (m-k+1) * (n-k+1)) per input.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim < 2 or min(s.shape[-2:]) < 2 or not np.isfinite(s).all():
        raise ValueError("need finite score matrices and at least two rows and slots")
    m, n = s.shape[-2:]
    bonus, settings = _offsets(m, n, profile, plan)
    base = plan.tau * s - 0.5 * plan.tau**2
    limit = min(m, n) * (np.max(np.abs(base)) + 6 * plan.tau**2 + 2 * math.log(max(m, n)))
    use_log = limit > 600
    if not use_log:
        base = np.exp(base)
    terms = []
    for k, adjust, offset in settings:
        h, w = m - k + 1, n - k + 1
        if not use_log:
            adjust = np.exp(adjust)
        for r in range(k):
            block = base[..., r:r + h, r:r + w]
            if use_log:
                local = block + adjust[r]
                if r:
                    rows = np.logaddexp.accumulate(last, axis=-2)
                    total = np.logaddexp.accumulate(rows, axis=-1)
                    if bonus:
                        total = np.logaddexp(total, rows + bonus + math.log(-math.expm1(-bonus)))
                    local = local + total
            else:
                local = block * adjust[r]
                if r:
                    rows = last.cumsum(axis=-2)
                    total = rows.cumsum(axis=-1)
                    if bonus:
                        total += math.expm1(bonus) * rows
                    local = local * total
            last = local
        if use_log:
            log_z = logsumexp(last, axis=(-2, -1))
        else:
            log_z = np.log(last.sum(axis=(-2, -1)))
        terms.append(log_z + offset)
    return np.logaddexp.reduce(np.stack(terms), axis=0)


def smooth_reference(m, n, profile, *, plan=Plan(), draws=19999, seed=37001, chunk=512):
    """Reusable simulated null for one fixed (m, n, profile, plan) under W."""
    if min(index(m), index(n)) < 2 or min(index(draws), index(chunk)) < 1:
        raise ValueError("invalid calibration sizes")
    root = smooth_root(n, profile)
    rng = np.random.default_rng(seed)
    scores = []
    for start in range(0, draws, chunk):
        z = rng.standard_normal((min(chunk, draws - start), m, n))
        z = (z - z.mean(axis=1, keepdims=True)) / math.sqrt(1 - 1 / m)
        scores.append(smooth_log(z @ root, profile, plan))
    return np.sort(np.concatenate(scores))
