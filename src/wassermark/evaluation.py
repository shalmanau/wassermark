"""Finite-sample evaluation for higher-is-more-marked scores.

Read research/methods/protocol.md for the two different exchangeability
assumptions. None of these functions fits a threshold on the test labels.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Integral

import numpy as np
from scipy.stats import beta, binom, binomtest


def _scores(values, *, ndim: int = 1) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != ndim or not values.size or not np.isfinite(values).all():
        raise ValueError(f"expected a nonempty finite {ndim}D array")
    return values


def _probability(value: float) -> float:
    p = float(value)
    if not 0 < p < 1:
        raise ValueError("probability must be strictly between 0 and 1")
    return p


def _ids(values: Iterable, *, unique: bool = False) -> list:
    if isinstance(values, (str, bytes)):
        raise ValueError("expected an iterable of source IDs, not one ID")
    values = list(values)
    if not values or any(
        not isinstance(x, (str, Integral))
        or isinstance(x, bool)
        or (isinstance(x, str) and not x.strip())
        for x in values
    ):
        raise ValueError("use nonempty string or integer source IDs")
    if unique and len(set(values)) != len(values):
        raise ValueError("expected one independent row per source")
    return values


def assert_disjoint_sources(**splits: Iterable) -> None:
    """Reject overlaps between splits, allowing repeats within a split."""
    seen = set()
    for name, ids in splits.items():
        current = set(_ids(ids))
        overlap = current.intersection(seen)
        if overlap:
            raise ValueError(f"{name} shares {len(overlap)} sources with earlier splits")
        seen.update(current)


def empirical_pvalues(calibration, scores) -> np.ndarray:
    """Right-tail conformal p-values conditional on a fixed scoring function.

    Each null query must be exchangeable with *calibration*, not necessarily
    with other queries. A calibration tie counts against detection.
    """
    null = np.sort(_scores(calibration))
    x = _scores(scores)
    count_ge = null.size - np.searchsorted(null, x, side="left")
    return (count_ge + 1) / (null.size + 1)


def empirical_threshold(calibration, alpha: float) -> float:
    """Return t for the strict rule score > t, equivalent to p <= alpha.

    Raise if even a score above every calibration value cannot be detected.
    """
    null = _scores(calibration)
    # Match the actual floating-point comparison p <= alpha. A raw floor can
    # be off by one (0.29 * 100), and decimal arithmetic fails for alpha=1/3.
    alpha = _probability(alpha)
    m = null.size + 1
    rank = math.floor(alpha * m)
    if (rank + 1) / m <= alpha:
        rank += 1
    elif rank / m > alpha:
        rank -= 1
    if rank == 0:
        raise ValueError("insufficient calibration rows to resolve this alpha")
    return float(np.partition(null, -rank)[-rank])


def np_threshold(calibration, alpha: float, confidence: float = 0.95) -> float:
    """Neyman–Pearson order statistic for a high-confidence FPR bound.

    With probability at least confidence over an iid null calibration set,
    the population probability of score > threshold is at most alpha. Fix
    the key and scoring rule first and use the same null population at test
    time. See Tong et al., arXiv:1608.03109, Proposition 1.
    """
    null = _scores(calibration)
    alpha = _probability(alpha)
    delta = 1 - _probability(confidence)
    # Find the largest descending rank r with P(Bin(n, alpha) < r) <= delta.
    lo, hi = 0, len(null) + 1
    while hi - lo > 1:
        r = (lo + hi) // 2
        if binom.cdf(r - 1, len(null), alpha) <= delta:
            lo = r
        else:
            hi = r
    if not lo:
        raise ValueError("insufficient calibration rows for this confidence and alpha")
    return float(np.partition(null, -lo)[-lo])


def key_pvalues(observed, references) -> np.ndarray:
    """Monte Carlo p-values over keys for one frozen statistic per document.

    Row i holds a document's scores under iid auxiliary keys. Under the null
    the observed key must also be exchangeable with those keys given the text.
    This is not a guarantee of document-level FPR for each fixed key.
    """
    x = _scores(observed)
    refs = _scores(references, ndim=2)
    if refs.shape[0] != x.size:
        raise ValueError("expected one reference row per document")
    return (1 + np.sum(refs >= x[:, None], axis=1)) / (refs.shape[1] + 1)


def rate(k: int, n: int, confidence: float = 0.95) -> dict:
    """Exact two-sided binomial interval plus a distinct one-sided upper bound.

    Use only with independent trials sharing a success probability. In the
    fixed-key protocol we condition on one threshold and one test stratum.
    """
    c = _probability(confidence)
    if (
        any(not isinstance(i, Integral) or isinstance(i, bool) for i in (k, n))
        or n <= 0
        or not 0 <= k <= n
    ):
        raise ValueError("expected integer counts with 0 <= k <= n and n > 0")
    k, n = int(k), int(n)
    tail = (1 - c) / 2
    return {
        "k": k,
        "n": n,
        "estimate": k / n,
        "confidence": c,
        "lo": float(beta.ppf(tail, k, n - k + 1)) if k else 0.0,
        "hi": float(beta.isf(tail, k + 1, n - k)) if k < n else 1.0,
        "upper_one_sided": float(beta.isf(1 - c, k + 1, n - k)) if k < n else 1.0,
    }


def rank_auc(positive, negative) -> float:
    """Probability of higher score on a positive with half credit for ties."""
    pos, neg = _scores(positive), np.sort(_scores(negative))
    left = np.searchsorted(neg, pos, side="left")
    right = np.searchsorted(neg, pos, side="right")
    return float(np.mean((left + right) * 0.5) / neg.size)


def fixed_key_report(
    calibration,
    negative,
    positive,
    *,
    calibration_ids,
    negative_ids,
    positive_ids,
    alpha: float,
    confidence: float = 0.95,
) -> dict:
    """Evaluate one fixed key and stratum on held-out documents.

    Use a single row per source per class. The same test prompt may have
    paired positive and negative completions, but cannot calibrate the score.
    """
    pools = [_scores(x) for x in (calibration, negative, positive)]
    ids = [_ids(x, unique=True) for x in (calibration_ids, negative_ids, positive_ids)]
    if any(len(s) != len(i) for s, i in zip(pools, ids)):
        raise ValueError("every score needs a source ID")
    assert_disjoint_sources(calibration=ids[0], test=ids[1] + ids[2])
    null, neg, pos = pools
    t = empirical_threshold(null, alpha)
    return {
        "nominal_fpr": float(alpha),
        "n_calibration": len(null),
        "threshold_strict_gt": t,
        "fpr": rate(np.count_nonzero(neg > t), len(neg), confidence),
        "tpr": rate(np.count_nonzero(pos > t), len(pos), confidence),
        "auroc": rank_auc(pos, neg),
    }


def paired_delta(
    a, b, source_ids, *, seed: int = 42, draws: int = 5000, confidence: float = 0.95
) -> dict:
    """Mean paired A minus B, percentile bootstrap over independent sources.

    Align rows by (source, seed, condition) first. Repeated rows for a source
    are averaged together, so even unequal group sizes get one vote per source.
    The CI is for these frozen models/keys and thresholds, and does not
    propagate calibration uncertainty. With few sources it is exploratory.
    """
    c = _probability(confidence)
    a, b = _scores(a), _scores(b)
    ids = _ids(source_ids)
    if not len(a) == len(b) == len(ids):
        raise ValueError("paired rows and IDs must have the same length")
    if not isinstance(draws, Integral) or isinstance(draws, bool) or draws < 2:
        raise ValueError("draws must be an integer >= 2")
    groups = {}
    for key, d in zip(ids, a - b):
        groups.setdefault(key, []).append(d)
    if len(groups) < 2:
        raise ValueError("need at least two independent sources for bootstrap")
    # Canonical group ordering keeps the sampled CI invariant to row order.
    keys = sorted(groups, key=lambda x: (isinstance(x, str), x))
    d = np.array([math.fsum(groups[x]) / len(groups[x]) for x in keys])
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    batch = max(1, 1_000_000 // len(d))
    for start in range(0, draws, batch):
        size = min(batch, draws - start)
        indices = rng.integers(len(d), size=(size, len(d)))
        samples[start : start + size] = d[indices].mean(axis=1)
    lo, hi = np.quantile(samples, [(1 - c) / 2, (1 + c) / 2])
    return {
        "delta": float(d.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n_sources": len(d),
        "n_pairs": len(ids),
        "confidence": c,
        "draws": int(draws),
        "seed": int(seed),
    }


def mcnemar_exact(a, b, source_ids) -> dict:
    """Exact two-sided McNemar test, one binary pair per independent source."""
    a, b = _scores(a), _scores(b)
    ids = _ids(source_ids, unique=True)
    if not len(a) == len(b) == len(ids):
        raise ValueError("paired rows and IDs must have the same length")
    if not (np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all()):
        raise ValueError("McNemar's test requires binary outcomes")
    wins = int(np.sum(a > b))
    losses = int(np.sum(b > a))
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    return {"a_only": wins, "b_only": losses, "n_sources": len(ids), "p": float(p)}


def holm_adjust(pvalues) -> np.ndarray:
    """Holm familywise correction, preserving the original index order."""
    p = _scores(pvalues)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must belong to [0, 1]")
    order = np.argsort(p)
    result = np.empty_like(p)
    scaled = p[order] * np.arange(len(p), 0, -1)
    result[order] = np.minimum(1.0, np.maximum.accumulate(scaled))
    return result
