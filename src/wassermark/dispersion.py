"""One-bit watermark by selecting a narrow band of semantic projections.

All array inputs use one row per semantic unit and one column per feature.
Pass L2-normalized embeddings unless testing an invariant of the score itself.
A score is computed on a single document and never needs the candidate pool.
See research/dispersion/protocol.md for assumptions and baseline definitions.
"""

from __future__ import annotations

import numpy as np
from scipy.special import chdtr, chdtrc, ndtr

METHODS = (
    "dispersion",
    "anchor_zero",
    "anchor_mean",
    "raw_energy",
    "semfield",
    "semfield_pl",
    "field_joint",
    "innovation",
    "innovation_residual",
    "trait_pos",
)


def _array(x, ndim):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all():
        raise ValueError(f"expected a nonempty finite {ndim}D array")
    return a


def _check_features(x, key, ndim, method):
    x = _array(x, ndim)
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    key = _array(key, 2 if method == "trait_pos" else 1)
    if x.shape[-1] != key.shape[-1]:
        raise ValueError("key and embeddings must have a common feature dimension")
    if method == "trait_pos" and x.shape[0] != key.shape[0]:
        raise ValueError("positional method requires one unit direction per position")
    return x, key


def key_for(seed, dimension, length, method):
    """Public research orientations, never use these seeds as private keys."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    rng = np.random.default_rng(seed)
    if method == "trait_pos":
        directions = rng.standard_normal((length, dimension))
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)
    return rng.standard_normal(dimension)


def minimum_dispersion(projections) -> np.ndarray:
    """Return one index per row minimizing the variance of selected values.

    Sweep the boundaries at which a nearest candidate changes. For a fixed
    combination its best free center is its mean. A global optimizer is among
    the combinations visited, because every chosen value must be nearest its
    own optimal center. Runtime O(L K log(L K)) for an L by K matrix.
    """
    z = _array(projections, 2)
    n, k = z.shape
    if n == 1 or k == 1:
        return np.zeros(n, dtype=np.intp)
    # Remove a common offset first to reduce cancellation in the variance.
    z = z - z.mean()
    v = np.sort(z, axis=1)
    left, right = v[:, :-1], v[:, 1:]
    order = np.argsort((left + right).ravel(), kind="stable")
    sums = np.empty(len(order) + 1)
    squares = np.empty_like(sums)
    sums[0] = v[:, 0].sum()
    squares[0] = v[:, 0] @ v[:, 0]
    sums[1:] = sums[0] + np.cumsum((right - left).ravel()[order])
    squares[1:] = squares[0] + np.cumsum((right**2 - left**2).ravel()[order])
    center = sums[np.argmin(squares - sums**2 / n)] / n
    return np.argmin(np.abs(z - center), axis=1)


def _projection(candidates, key):
    denom = np.linalg.norm(candidates, axis=-1)
    return np.divide(
        candidates @ key, denom, out=np.zeros_like(denom), where=denom > 0
    )


def _greedy(x, key, lock=False):
    """SemField eqs. (8)–(10), with optional eq. (12) polarity locking."""
    choice = np.empty(len(x), dtype=np.intp)
    total = np.zeros(x.shape[-1])
    sign = 1
    for i, row in enumerate(x):
        scores = _projection(total + row, key)
        if i == 0 and lock:
            index = np.argmax(np.abs(scores))
            sign = 1 if scores[index] >= 0 else -1
        else:
            index = np.argmax(sign * scores)
        choice[i] = index
        total += row[index]
    return choice


def _joint_field(x, key):
    """Stronger post-hoc control. Two polarities and three coordinate passes."""
    best = None
    best_abs = -1
    for direction in (key, -key):
        choice = _greedy(x, direction)
        total = x[np.arange(len(x)), choice].sum(axis=0)
        for _ in range(3):
            previous = choice.copy()
            for i, row in enumerate(x):
                total -= row[choice[i]]
                choice[i] = np.argmax(_projection(total + row, direction))
                total += row[choice[i]]
            if np.array_equal(previous, choice):
                break
        score = abs(float(_projection(total, direction)))
        if score > best_abs:
            best, best_abs = choice, score
    return best


def _innovation_residual(x, key):
    """Upper-tail SemField control after projecting out the previous span."""
    choice = np.empty(len(x), dtype=np.intp)
    history = np.empty((len(x), x.shape[-1]))
    for i, row in enumerate(x):
        norms = np.linalg.norm(row, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("span-residual selection requires nonzero features")
        original = row / norms
        residual = original
        if i:
            _, s, vt = np.linalg.svd(history[:i], full_matrices=False)
            basis = vt[s > s[0] * max(i, x.shape[-1]) * np.finfo(np.float64).eps]
            residual = original - (original @ basis.T) @ basis
            norms = np.linalg.norm(residual, axis=1, keepdims=True)
            residual = np.divide(residual, norms, out=original.copy(), where=norms > 1e-12)
        choice[i] = np.argmax(np.abs(residual @ key))
        history[i] = original[choice[i]]
    return choice


def select(candidates, key, method="dispersion") -> np.ndarray:
    """Choose one candidate per unit. Input has shape [units, choices, d]."""
    x, key = _check_features(candidates, key, 3, method)
    if method == "trait_pos":
        z = np.einsum("lkd,ld->lk", x, key)
        # Ordinary score, choose the sign with the largest aggregate.
        if z.max(axis=1).sum() >= -z.min(axis=1).sum():
            return np.argmax(z, axis=1)
        return np.argmin(z, axis=1)
    if method in ("semfield", "semfield_pl"):
        return _greedy(x, key, lock=method == "semfield_pl")
    if method == "field_joint":
        return _joint_field(x, key)
    if method == "innovation_residual":
        return _innovation_residual(x, key)
    z = x @ key
    if method == "innovation":
        return np.argmax(np.abs(z), axis=1)
    if method in ("anchor_zero", "anchor_mean"):
        center = 0 if method == "anchor_zero" else z.mean()
        return np.argmin(np.abs(z - center), axis=1)
    return minimum_dispersion(z)


def _center(x):
    # Subtract row zero first so a constant matrix becomes exactly zero.
    y = x - x[:1]
    return y - y.mean(axis=0)


def span_energy(embeddings, key, *, center=True) -> tuple[float, int]:
    """Return squared projection of the key on the row span, and its rank."""
    x = _array(embeddings, 2)
    g = _array(key, 1)
    if x.shape[1] != g.shape[0]:
        raise ValueError("key and embeddings must have a common feature dimension")
    _, singular, vt = np.linalg.svd(_center(x) if center else x, full_matrices=False)
    tolerance = singular[0] * max(x.shape) * np.finfo(np.float64).eps
    rank = int(np.count_nonzero(singular > tolerance))
    coordinates = vt[:rank] @ g
    return float(coordinates @ coordinates), rank


def analytic_pvalue(embeddings, key, method="dispersion") -> float:
    """Right significance direction for each statistic, conditional on text.

    The Gaussian/chi-square formulas are over random keys. TraitMark uses
    the paper's normal approximation for unit-sphere directions. Calibrate
    with held-out text for deployment with a fixed key.
    """
    x, g = _check_features(embeddings, key, 2, method)
    if method == "raw_energy":
        raise ValueError("raw_energy requires empirical calibration")
    if method == "trait_pos":
        variance = np.square(x).sum() / x.shape[1]
        z = np.sum(x * g) / np.sqrt(variance) if variance > 0 else 0
        return float(2 * ndtr(-abs(z)))
    if method in ("semfield", "semfield_pl", "field_joint"):
        total = x.sum(axis=0)
        if not np.any(total):
            return 1.0
        z = float(_projection(total, g))
        return float(ndtr(-z) if method == "semfield" else 2 * ndtr(-abs(z)))
    low_tail = method not in ("innovation", "innovation_residual")
    q, rank = span_energy(x, g, center=low_tail)
    if rank == 0:
        return 1.0
    return float(chdtr(rank, q) if low_tail else chdtrc(rank, q))


def score(embeddings, key, method="dispersion") -> float:
    """Higher is more marked. Input has shape [units, d]."""
    if method == "raw_energy":
        x, g = _check_features(embeddings, key, 2, method)
        y = _center(x)
        total = np.square(y).sum()
        # A constant document carries no evidence and gets the lowest score.
        return -float(np.square(y @ g).sum() / total) if total else -float(g @ g)
    p = analytic_pvalue(embeddings, key, method)
    return -float(np.log(max(p, np.finfo(np.float64).tiny)))
