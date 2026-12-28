"""P3 candidate allocation and matched reader. No sentence permutation."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import gammainc, gammaincinv, log_ndtr, ndtr, xlogy
from scipy.stats import binom

from research.prose_choice.prepare import split


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if x.ndim < 2 or not np.isfinite(x).all() or np.min(norms) <= 1e-12:
        raise ValueError("expected finite vectors of positive length")
    return x / norms


def feature(x, q=None):
    """The source-free feature requires the observed English or translated text only."""
    x = unit(x)
    if q is None:
        return x
    shift = x - unit(q)
    norms = np.linalg.norm(shift, axis=-1, keepdims=True)
    return np.divide(shift, norms, out=x.copy(), where=norms > 1e-7)


def directions(seed, m, d):
    return np.random.default_rng(seed).standard_normal((m, d))


def quota_choice(scores, order):
    """Maximize utility for exchangeable rows. Identify the first row after shuffling."""
    b, k = scores.shape
    if b % k or b < k:
        raise ValueError("expected a positive integral quota")
    labels = linear_sum_assignment(np.repeat(scores[order], b // k, axis=1), maximize=True)[1]
    return int(labels[order.argmin()] // (b // k))


def allocate(v, g, rng, quota=4):
    """One scored proposal per sentence. The primary key is g, all other draws are private."""
    m, k, d = v.shape
    if g.shape != (m, d) or quota < 1:
        raise ValueError("one key direction per sentence and positive quota required")
    b = k * quota
    h = np.concatenate((g[:, None], rng.standard_normal((m, b - 1, d))), axis=1)
    z = log_ndtr(h @ v.swapaxes(1, 2))
    return np.array([quota_choice(row, rng.permutation(b)) for row in z])


def gamma_pvalue(z):
    z = np.asarray(z, dtype=np.float64)
    if not z.ndim or z.shape[-1] < 1 or not np.isfinite(z).all():
        raise ValueError("a finite sequence of projections is required")
    return gammainc(z.shape[-1], -log_ndtr(z).sum(axis=-1))


def detect(v, seed):
    m, d = v.shape
    g = directions(seed, m, d)
    return float(gamma_pvalue((g * unit(v)).sum(axis=-1)))


def read_text(text, seed, encoder, source=None, expected=None):
    """Reading with the single permanent seed works without source/IDs/answer history."""
    parts = split(text)
    if not parts or (expected is not None and len(parts) != expected):
        return 1.0
    anchors = None if source is None else split(source)
    if anchors is not None and len(anchors) != len(parts):
        return 1.0
    vecs = encoder.encode(parts + (anchors or []))
    q = None if anchors is None else vecs[len(parts):]
    return detect(feature(vecs[:len(parts)], q), seed)


def panel_readings(panel, y):
    """For each observed unit give four centered cosine scores and the nearest label."""
    sim = unit(y) @ unit(panel).swapaxes(-1, -2)
    nearest = np.argmax(sim, axis=-1)
    diff = sim - sim.mean(axis=-1, keepdims=True)
    scale = np.sqrt(np.square(diff).mean(axis=-1, keepdims=True))
    centered = np.divide(diff, scale, out=np.zeros_like(diff), where=scale > 1e-9)
    return centered, nearest


def conditional(scores, target):
    """Exact conservative upper rank per passage. Block sums keep memory independent of J**m."""
    scores = np.asarray(scores, dtype=np.float64)
    target = np.asarray(target)
    count, m, j = scores.shape
    if target.shape != (count, m) or (target < 0).any() or (target >= j).any():
        raise ValueError("out-of-range target or wrong number of labels")
    if j**m > 65536 or not np.isfinite(scores).all():
        raise ValueError("this pilot uses only short panels with finite scores")
    actual = np.take_along_axis(scores, target[..., None], axis=2).sum(axis=(1, 2))
    left = np.zeros((count, 1))
    for i in range(m - 1):
        left = (left[..., None] + scores[:, i, None]).reshape(count, -1)
    hits = np.zeros(count, dtype=int)
    for col in scores[:, -1].T:
        hits += (left >= (actual - col - 1e-10)[:, None]).sum(axis=1)
    if not (hits >= 1).all():
        raise ArithmeticError("actual target missing from the randomization distribution")
    return hits / j**m


def panel_hit(nearest, target, j):
    return binom.sf((nearest == target).sum(-1) - 1, nearest.shape[-1], 1/j)


def rank_lr(j, k):
    return j * np.diff((np.arange(j + 1, dtype=float) / j)**k)


@lru_cache(maxsize=24)
def rank_products(m, j, k):
    if min(m, j, k) < 1 or j**m > 65536:
        raise ValueError("unsupported enumeration size")
    log_w = np.log(rank_lr(j, k))
    scores = np.array([0.0])
    for _ in range(m):
        scores = (scores[:, None] + log_w).ravel()
    return np.sort(scores)


def finite_test(estimated_ranks, j=4, k=4):
    """Ranks are encoded as 0, ..., J-1, with J-1 the most desirable rank."""
    null = rank_products(estimated_ranks.shape[-1], j, k)
    actual = np.log(rank_lr(j, k))[estimated_ranks].sum(axis=-1)
    return (len(null) - np.searchsorted(null, actual - 1e-10)) / len(null)


def power_limits(m, k, alpha, j=4):
    if m < 1 or k < 1 or not 0 < alpha < 1:
        raise ValueError("invalid operating point")
    logs = rank_products(m, j, k)[::-1]
    masses = np.exp(logs) / len(logs)
    n = int(alpha * len(logs))
    with_ties = masses[:n].sum() + (alpha * len(logs) - n) * masses[n]
    tail_size = len(logs) - np.searchsorted(logs[::-1], logs - 1e-10)
    allowed = tail_size <= alpha * len(logs)
    if not math.isclose(masses.sum(), 1):
        raise ArithmeticError("alternative masses do not sum to one")
    return {
        "m": m, "k": k, "j": j, "fpr": alpha,
        "iid_continuous": float(gammainc(m, k * gammaincinv(m, alpha))),
        "iid_finite_randomized": float(with_ties),
        "iid_finite_conservative": float(masses[allowed].sum()),
        "iid_finite_conservative_fpr": float(allowed.mean()),
        "whole_panel": min(1.0, alpha * j**m),
        "kl_ceiling": m * (math.log(k) - 1 + 1 / k),
    }


def binary_kl(t, a):
    return float(xlogy(t, t / a) + xlogy(1-t, (1-t) / (1-a)))


def normal_readout(x, g, chosen):
    scores = np.einsum("mid,bmd->bmi", x, g)
    squares = (x*x).sum(axis=-1)
    positions = np.arange(len(x))
    total = scores[np.arange(len(g))[:, None], positions, chosen].sum(axis=-1)
    denom = np.sqrt(squares[positions, chosen].sum(axis=-1))
    value = np.divide(total, denom, out=np.zeros_like(total), where=denom > 1e-12)
    return np.where(denom > 1e-12, ndtr(-value), 1.0)

