"""H9. Balanced choice among K candidates, read using an available source.

This module consumes vectors only. An ordinary recipient needs both the
ordered observations and the matching original prompts for the anchor modes.
No pool, chosen indices, or sender-only tie noise is needed by the reader.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import helmert
from scipy.special import ndtr


BINS = (.70, .80, .85, .90, .95)
MODES = ("anchor", "raw", "subtract", "subtract_unit", "tangent", "radial")


def _array(x, ndim):
    a = np.asarray(x, dtype=float)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all():
        raise ValueError(f"expected a finite nonempty {ndim}D array")
    return a


def _unit(a):
    norms = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.min(norms) < 1e-12:
        raise ValueError("the embedding cannot vanish")
    return a / norms


def balanced_frame(proposals, *, rcond=1e-6):
    """Return B and H-BB' for uniformly winning Gaussian scores, even with ties.

    The rows are formed in a fixed orthogonal complement of the all-ones
    vector. Keeping tiny singular values cannot reintroduce a common mode.
    """
    x = _unit(_array(proposals, 2))
    k, d = x.shape
    if k < 2 or not 0 < rcond < 1:
        raise ValueError("need at least two candidates and a relative rank tolerance")
    q = helmert(k, full=False).T
    u, s, vt = np.linalg.svd(q.T @ (x - x[:1]), full_matrices=False)
    threshold = max(rcond * s[0], np.finfo(float).eps * max(k, d) * math.sqrt(k))
    rank = int(np.sum(s > threshold))
    left = q @ u[:, :rank]
    b = left @ vt[:rank]
    if rank == k - 1:
        noise = np.zeros((k, k))
    else:
        noise = q @ q.T - left @ left.T
    return b, noise


def choose(proposals, directions, auxiliary):
    """Choose one candidate per position. Directions and noise must be fresh."""
    x = _array(proposals, 3)
    g, h = _array(directions, 2), _array(auxiliary, 2)
    if g.shape != (len(x), x.shape[-1]) or h.shape != x.shape[:2]:
        raise ValueError("require one d-vector and one K-vector per position")
    indices = []
    for row, key, extra in zip(x, g, h, strict=True):
        b, noise = balanced_frame(row)
        indices.append(int(np.argmax(b @ key + noise @ extra)))
    return np.array(indices)


def max_mean(k):
    """Mean of the maximum of K iid standard normals, for the tested K."""
    if k == 2:
        return 1 / math.sqrt(math.pi)
    if k == 4:
        return 6 * (.25 + math.asin(1/3) / (2 * math.pi)) / math.sqrt(math.pi)
    raise ValueError("the pilot supports K=2 or K=4")


def moments(pools):
    """Return V_ij = E[g_i 1{j wins in position i}] by Gaussian regression."""
    pools = _array(pools, 3)
    k = pools.shape[1]
    factor = max_mean(k) / (k - 1)
    return factor * np.stack([balanced_frame(row)[0] for row in pools])


def _coordinates(source, observed):
    r = _unit(_array(source, 2))
    y = np.asarray(observed, dtype=float)
    if y.ndim not in (2, 3) or (y.shape[0], y.shape[-1]) != r.shape:
        raise ValueError("expected one source for each observation or group")
    y = _unit(_array(y, y.ndim))
    if y.ndim == 3:
        r = np.broadcast_to(r[:, None, :], y.shape)
    cosine = np.clip(np.sum(r * y, axis=-1), -1, 1)
    residual = y - cosine[..., None] * r
    scale = np.linalg.norm(residual, axis=-1, keepdims=True)
    t = np.divide(residual, scale, out=np.zeros_like(y), where=scale > 1e-8)
    bins = np.searchsorted(BINS, cosine, side="right")
    return r, y, t, bins


@dataclass(frozen=True)
class Readout:
    coefficients: np.ndarray

    def features(self, source, observed, mode="anchor"):
        """Vector contribution for each aligned row. Zero features are allowed."""
        if mode not in MODES:
            raise ValueError("unknown readout mode")
        if mode == "raw":
            # The reference-free control genuinely ignores the source.
            y = np.asarray(observed)
            if y.ndim not in (2, 3):
                raise ValueError("expected observed vectors or groups")
            return _unit(_array(y, y.ndim))
        r, y, t, bins = _coordinates(source, observed)
        if mode == "tangent":
            return t
        if mode == "subtract":
            return y - r
        if mode == "subtract_unit":
            delta = y - r
            scale = np.linalg.norm(delta, axis=-1, keepdims=True)
            return np.divide(delta, scale, out=np.zeros_like(y), where=scale > 1.e-8)
        weights = _array(self.coefficients, 2)
        if weights.shape != (len(BINS) + 1, 2):
            raise ValueError("two fixed coefficients are required in each cosine bin")
        out = r * weights[bins, 0, None]
        if mode != "radial":
            out += t * weights[bins, 1, None]
        return out

    def pvalue(self, source, observed, directions, mode="anchor"):
        """Detect once on aligned rows, or align shortened sequences by content.

        A partial match is supported only when one side retains its full
        length. The corresponding position in this side identifies the key.
        """
        y, g = _array(observed, 2), _array(directions, 2)
        if mode != "raw":
            r = _unit(_array(source, 2))
            if r.shape[1] != y.shape[1] or g.shape != (max(len(y), len(r)), y.shape[1]):
                raise ValueError("one full side is required to infer the key positions")
            if len(r) < len(y):
                indices = monotone_match(r @ _unit(y).T)
                y, g = y[indices], g[indices]
            elif len(r) > len(y):
                indices = monotone_match(_unit(y) @ r.T)
                r, g = r[indices], g[indices]
            source = r
        if g.shape != y.shape:
            raise ValueError("key dimensions differ from observations")
        weights = self.features(source, y, mode)
        norm = np.linalg.norm(weights)
        return float(ndtr(-np.sum(weights * g) / norm)) if norm > 1.e-12 else 1.


def fit(source, proposals, observed):
    """Fit readout from paired training alternatives without sampling keys."""
    x = _array(proposals, 3)
    if np.shape(observed) != x.shape:
        raise ValueError("translations and candidates must be aligned")
    v = moments(x)
    r, _, t, bins = _coordinates(source, observed)
    weights = np.zeros((len(BINS)+1, 2))
    for j in range(len(weights)):
        keep = bins == j
        for axis, vector in enumerate((r, t)):
            e = vector[keep]
            mass = np.sum(e * e)
            if mass > 0:
                weights[j, axis] = x.shape[1] * np.sum(v[keep] * e) / mass
    return Readout(weights)


def geometry(source, proposals, observed, readout, mode="anchor"):
    """Analytic signal proxy and finite mean bound, assuming intact alignment."""
    v = moments(proposals)
    r, _, t, _ = _coordinates(source, observed)
    u = readout.features(source, observed, mode)
    if u.shape != v.shape:
        raise ValueError("predictions and translations must have equal shape")
    k = v.shape[1]
    a = np.sum(v * u, axis=(1, 2))
    d = np.sum(u * u, axis=(1, 2)) / k
    limit = float(a.mean() / math.sqrt(d.mean())) if d.mean() else 0.
    proj2 = sum(np.sum(e * v, axis=-1) ** 2 for e in (r, t))
    upper = float(math.sqrt(k * proj2.sum(axis=1).mean()))
    return dict(signal=float(a.mean()), noise=float(d.mean()), proxy=limit, upper=upper)


def monotone_match(similarity):
    """Match every shorter row to an increasing subset of the longer columns.

    Input shape (..., m, n), m <= n. Maximize total similarity, choosing the
    lexicographically first optimum. Time O(m(n-m+1)) per instance.
    """
    a = np.asarray(similarity, dtype=float)
    if a.ndim < 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("need a finite, nonempty similarity matrix")
    m, n = a.shape[-2:]
    if n < m:
        raise ValueError("the shorter sequence must be the rows")
    batch = a.shape[:-2]
    width = n - m + 1
    # row i may occupy column i + j. Feasible offsets j are nondecreasing.
    choose = np.empty((*batch, m, width), dtype=np.intp)
    best = np.zeros((*batch, width))
    for i in range(m - 1, -1, -1):
        values = a[..., i, i:i+width] + best
        best[..., -1] = values[..., -1]
        choose[..., i, -1] = width - 1
        for j in range(width - 2, -1, -1):
            take = values[..., j] >= best[..., j+1]
            best[..., j] = np.where(take, values[..., j], best[..., j+1])
            choose[..., i, j] = np.where(take, j, choose[..., i, j+1])
    offset = np.zeros((*batch, 1), dtype=np.intp)
    answer = np.empty((*batch, m), dtype=np.intp)
    for i in range(m):
        offset = np.take_along_axis(choose[..., i, :], offset, axis=-1)
        answer[..., i] = i + offset[..., 0]
    return answer
