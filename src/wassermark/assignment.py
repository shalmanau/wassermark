"""Semantic slot assignment, monotone partial matchings and evidence scores.

Only for a service explicitly free to reorder independent items. The slot count
is part of the service specification, never estimated by trying many lengths.
See research/assignment/PROTOCOL.md for the two different null hypotheses.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from operator import index

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from scipy.stats import norm

from .semantic import inversion_pvalue


@dataclass(frozen=True)
class Plan:
    """Predeclared mixture of alignment lengths, in descending order."""
    tau: float = 1.5
    extra_skips: int = 2
    skip_ratio: float = 0.15

    def mixture(self, m, n):
        if not math.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau must be finite and positive")
        if index(self.extra_skips) < 0 or not 0 < self.skip_ratio <= 1:
            raise ValueError("invalid mixture weights")
        k = min(m, n)
        lengths = np.arange(k, max(0, k - self.extra_skips - 1), -1)
        log_weights = np.arange(len(lengths)) * np.log(self.skip_ratio)
        return lengths, log_weights - logsumexp(log_weights)


def slot_key(seed, slots, dim):
    """Public research seeds are for reproducibility only."""
    if index(slots) < 2 or index(dim) < 1:
        raise ValueError("need at least two slots and one feature")
    return np.random.default_rng(seed).standard_normal((slots, dim))


def transform(x, *, whiten=True, rcond=1e-6):
    """Return a row-unit, permutation-equivariant representation or abstain."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("expected finite features with shape (items, dimensions)")
    if not 0 < rcond < 1:
        raise ValueError("invalid relative rank tolerance")
    m, d = x.shape
    if m < 2 or m-1 > d:
        return None
    scale = np.linalg.norm(x, axis=1, keepdims=True)
    if np.min(scale) <= np.finfo(float).tiny:
        return None
    x = x / scale
    y = x - x.mean(0)
    u, s, vt = np.linalg.svd(y, full_matrices=False)
    if s[m-2] <= max(rcond * s[0], np.finfo(float).eps * max(m, d) * math.sqrt(m)):
        return None
    if whiten:
        return (u[:, :m-1] @ vt[:m-1]) / math.sqrt(1 - 1/m)
    scales = np.linalg.norm(y, axis=1, keepdims=True)
    if np.min(scales) < np.finfo(float).eps:
        return None
    return y / scales


def slot_scores(x, key, *, whiten=True):
    key = np.asarray(key, dtype=np.float64)
    if key.ndim != 2 or key.shape[0] < 2 or not np.isfinite(key).all():
        raise ValueError("key must have shape (slots, dimensions) and finite values")
    b = transform(x, whiten=whiten)
    if b is None:
        return None
    if b.shape[1] != key.shape[1]:
        raise ValueError("feature and key dimensions differ")
    return b @ key.T


def _optimal(scores, check_unique):
    rows, cols = linear_sum_assignment(scores, maximize=True)
    if check_unique:
        value = scores[rows, cols].sum()
        # Every alternative differs by at least one of the selected edges.
        for i, j in zip(rows, cols):
            other = scores.copy()
            other[i, j] = -np.inf
            a, b = linear_sum_assignment(other, maximize=True)
            if value - other[a, b].sum() <= 1e-10 * max(1., abs(value)):
                return None
    return rows, cols


def assign_items(x, key, *, whiten=True):
    """Return row indices for the slots. Return None if marking is unsafe."""
    if len(x) != len(key):
        raise ValueError("embedding requires exactly one input item per slot")
    s = slot_scores(x, key, whiten=whiten)
    if s is None:
        return None
    match = _optimal(s, True)
    if match is None:
        return None
    rows, cols = match
    return rows[np.argsort(cols)]


def _matrix(s):
    s = np.asarray(s, dtype=np.float64)
    if s.ndim < 2 or min(s.shape[-2:]) < 1 or not np.isfinite(s).all():
        raise ValueError("expected finite nonempty matrices")
    return s


def reassignment_pvalue(scores, *, check_unique=True):
    """Kendall lower tail on the optimal matching's column order."""
    s = _matrix(scores)
    if s.ndim != 2:
        raise ValueError("only one score matrix is supported")
    if min(s.shape) < 2:
        return 1.
    match = _optimal(s, check_unique)
    if match is None:
        return 1.
    _, cols = match  # SciPy sorts the matched row indices.
    a, b = np.triu_indices(len(cols), k=1)
    return inversion_pvalue(len(cols), int(np.sum(cols[a] > cols[b])))


def diagonal_pvalue(scores):
    """Known alignment baseline. Truncate mismatched lengths at the end."""
    s = _matrix(scores)
    z = np.trace(s, axis1=-2, axis2=-1) / math.sqrt(min(s.shape[-2:]))
    return norm.sf(z)


def monotone_logs(log_weights):
    """log M_k for k=0,...,min(m,n), counting each matching exactly once.

    D_k[i,j] is the total weight of paths ending at (i+k-1,j+k-1).
    Prefix sums over *strictly earlier* endpoints avoid counting the same
    pair of gaps twice. A leading batch of matrices is allowed.
    """
    s = _matrix(log_weights)
    m, n = s.shape[-2:]
    logs = np.zeros(s.shape[:-2] + (min(m,n)+1,), dtype=np.float64)
    # Fast branch for the ordinary score range. Otherwise use log space.
    if min(m,n) * (np.max(np.abs(s)) + 2 * math.log(max(m,n))) > 600:
        last = s
        for k in range(1, min(m,n)+1):
            if k > 1:
                cum = np.logaddexp.accumulate(np.logaddexp.accumulate(last, axis=-1), axis=-2)
                last = cum[..., :-1, :-1] + s[..., k-1:, k-1:]
            logs[..., k] = logsumexp(last, axis=(-2, -1))
        return logs
    a = np.exp(s)
    last = a
    for k in range(1, min(m,n)+1):
        if k > 1:
            cum = last.cumsum(axis=-1).cumsum(axis=-2)
            last = cum[..., :-1, :-1] * a[..., k-1:, k-1:]
        logs[..., k] = np.log(last.sum(axis=(-2,-1)))
    return logs


@lru_cache(maxsize=12)
def _subsets(n):
    states = np.arange(2**n, dtype=np.int32)
    transitions = [(states[states & (1<<j) == 0], states[states & (1<<j) != 0])
                   for j in range(n)]
    sizes = np.fromiter((i.bit_count() for i in range(2**n)), int)
    groups = [np.flatnonzero(sizes == k) for k in range(n+1)]
    return transitions, groups


def matching_logs(log_weights):
    """log T_k over all matchings. O(max(m,n)*r*2**r) time for r=min(m,n)."""
    s = _matrix(log_weights)
    if s.ndim != 2:
        raise ValueError("exact subset computation is per document")
    if s.shape[1] > s.shape[0]:
        s = s.T
    m, n = s.shape
    if n > 16:
        raise ValueError("exact conditional evidence is limited to 16 matched items")
    transitions, groups = _subsets(n)
    if n * (np.max(np.abs(s)) + 2 * math.log(m)) > 600:
        dp = np.full(2**n, -np.inf)
        dp[0] = 0.
        for row in s:
            new = dp.copy()
            for a, (src, dst) in zip(row, transitions):
                new[dst] = np.logaddexp(new[dst], dp[src]+a)
            dp = new
        return np.asarray([logsumexp(dp[ids]) for ids in groups])
    dp = np.zeros(2**n)
    dp[0] = 1
    for row in np.exp(s):
        new = dp.copy()  # current input left unmatched
        for a, (src, dst) in zip(row, transitions):
            new[dst] += dp[src]*a
        dp = new
    return np.log([dp[ids].sum() for ids in groups])


def evidence_log(scores, plan=Plan(), *, conditional=False):
    """Log e-value of the predeclared mixture. Higher values favor marking."""
    s = _matrix(scores)
    m,n = s.shape[-2:]
    lengths, log_priors = plan.mixture(m,n)
    a = plan.tau*s - 0.5*plan.tau**2
    mono = monotone_logs(a)[..., lengths]
    if conditional:
        offset = np.asarray([math.lgamma(int(k)+1) for k in lengths]) - matching_logs(a)[lengths]
    else:
        offset = -np.log([float(math.comb(m,int(k))*math.comb(n,int(k))) for k in lengths])
    return logsumexp(mono + offset + log_priors, axis=-1)


def e_to_p(log_e):
    return np.exp(-np.maximum(0., log_e))


def null_table(m, n, *, plan=Plan(), draws=19999, seed=37001, chunk=512, raw_rows=None):
    """Sorted reference log evidence for a *single* predetermined test.

    The default reference is reusable across full-rank W text at this (m,n).
    Supplying raw_rows produces the conditional Gaussian null specific to R.
    """
    if any(index(t) < 1 for t in (m,n,draws,chunk)) or m < 2:
        raise ValueError("invalid null table size")
    root = None
    if raw_rows is not None:
        b = _matrix(raw_rows)
        if b.ndim != 2 or b.shape[0] != m or not np.allclose(np.linalg.norm(b,axis=1), 1.):
            raise ValueError("need m unit feature rows")
        u, s, _ = np.linalg.svd(b, full_matrices=False)
        root = u * s
    rng = np.random.default_rng(seed)
    scores = []
    for pos in range(0, draws, chunk):
        batch = min(chunk, draws-pos)
        z = rng.standard_normal((batch, m if root is None else root.shape[1], n))
        if root is None:
            z = (z - z.mean(axis=1, keepdims=True))/math.sqrt(1-1/m)
        else:
            z = root @ z
        scores.append(evidence_log(z, plan))
    return np.sort(np.concatenate(scores))


def calibrated_pvalue(log_e, reference):
    """Upper tail including ties. Reference must be sorted ascending."""
    ref = np.asarray(reference, dtype=np.float64)
    if ref.ndim != 1 or not ref.size or not np.isfinite(ref).all() or np.any(ref[1:] < ref[:-1]):
        raise ValueError("expected sorted finite reference log evidence")
    if not np.isfinite(log_e).all():
        raise ValueError("log evidence must be finite")
    return (len(ref)+1-np.searchsorted(ref, log_e, side="left"))/(len(ref)+1)


@dataclass(frozen=True)
class Detection:
    valid: bool
    n_items: int
    n_slots: int
    log_e: float | None
    pvalue: float
    calibration: str


def detect_items(x, key, *, plan=Plan(), mode="gaussian", reference=None, whiten=True):
    """One detector for text from any architecture, given item embeddings."""
    if mode not in {"conditional", "gaussian", "simulated"}:
        raise ValueError("invalid mode")
    if mode == "simulated" and (not whiten or reference is None):
        raise ValueError("simulated mode requires W and its matching precomputed null")
    s = slot_scores(x, key, whiten=whiten)
    m, n = len(x), len(key)
    if s is None:
        return Detection(False,m,n,None,1.,mode)
    log_e = float(evidence_log(s,plan,conditional=mode=="conditional"))
    pvalue = calibrated_pvalue(log_e,reference) if mode=="simulated" else e_to_p(log_e)
    return Detection(True, m, n, log_e, float(pvalue), mode)
