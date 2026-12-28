"""H6a. Fixed-order selection from translated pairs of candidate groups.

Fit on public candidate groups before drawing any working key. At inference
the encoder sees only the source pool. The detector sees only the ordered
observations, never the source IDs, alternatives, or paired translations.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from operator import index

import numpy as np
from scipy.spatial import ConvexHull
from scipy.special import ndtr


METHODS = (
    "direct", "residual", "raw", "center", "length",
    "cca", "cca_global", "cca_mono", "orthogonal", "direct_mono", "direct_center",
)


def _array(x, ndim):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all():
        raise ValueError(f"expected a finite nonempty {ndim}D array")
    return a


def _unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-12)


def _vertices(x):
    """Exclude duplicates (first wins) and points with no winning region."""
    keep = np.sort(np.unique(x, axis=0, return_index=True)[1])
    if len(keep) <= 2:
        return keep
    shift = x[keep] - x[keep[0]]
    u, s, _ = np.linalg.svd(shift, full_matrices=False)
    rank = int((s > np.finfo(float).eps * max(shift.shape) * s[0]).sum())
    if rank == 1:
        return keep[[np.argmin(u[:, 0]), np.argmax(u[:, 0])]]
    if rank == 2 and len(keep) == 4:
        # Invertible coordinate rescaling does not alter the hull.
        return keep[ConvexHull(u[:, :2]).vertices]
    return keep


def winner_moments(features):
    """Return V_j = E[z * 1{j wins}] for z standard normal, 1 <= K <= 4.

    Uses the Gaussian boundary integral, not a Monte Carlo approximation.
    Handles duplicated points, a collinear third point, and planar interiors.
    For larger K the conditioned orthant probabilities need another method.
    """
    x = _array(features, 2)
    if len(x) > 4:
        raise ValueError("the closed form supports at most four candidates")
    v = np.zeros_like(x)
    keep = _vertices(x)
    for j, k in combinations(keep, 2):
        delta = x[j] - x[k]
        direction = delta / np.linalg.norm(delta)
        if len(keep) == 2:
            probability = 1.0
        elif len(keep) == 3:
            probability = 0.5
        else:
            others = [idx for idx in keep if idx != j and idx != k]
            offsets = x[j] - x[others]
            plane = offsets - np.outer(offsets @ direction, direction)
            lengths = np.linalg.norm(plane, axis=1)
            if np.min(lengths) <= np.finfo(float).tiny:
                raise ArithmeticError("degenerate boundary of candidate hull")
            a, b = plane / lengths[:, None]
            # Half the supplementary angle, stable also for opposite normals.
            probability = math.atan2(np.linalg.norm(a + b), np.linalg.norm(a - b)) / math.pi
        contribution = probability / math.sqrt(2 * math.pi) * direction
        v[j] += contribution
        v[k] -= contribution
    return v


def expected_rows(proposed, observed):
    """Exact mean per marked unit given aligned candidate and readout vectors."""
    x, y = _array(proposed, 3), _array(observed, 3)
    if x.shape != y.shape:
        raise ValueError("generator and readout must have the same shape")
    return np.array([np.sum(winner_moments(a) * b) for a, b in zip(x, y, strict=True)])


def key_matrix(seed, n, dim):
    if min(index(n), index(dim)) < 1:
        raise ValueError("need positive length and dimension")
    return np.random.default_rng(seed).standard_normal((n, dim))


def _lengths(lengths, shape):
    lens = np.asarray(lengths, dtype=np.float64)
    if lens.shape != shape or not np.isfinite(lens).all() or np.any(lens < 0):
        raise ValueError("expected one nonnegative word count per text")
    return np.log1p(lens)


@dataclass(frozen=True)
class Preparation:
    mode: str
    mean: np.ndarray
    slope: np.ndarray
    mean_log_length: float

    def apply(self, vectors, lengths):
        x = np.asarray(vectors, dtype=np.float64)
        if x.ndim not in (2, 3) or x.shape[-1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("unexpected embedding width or invalid vectors")
        delta = _lengths(lengths, x.shape[:-1]) - self.mean_log_length
        if self.mode == "length":
            return delta[..., None]
        return _unit(x - self.mean - delta[..., None] * self.slope)


def _prepare(x, y, lx, ly, mode):
    both = np.vstack([x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])])
    lens = np.concatenate([lx.ravel(), ly.ravel()])
    mean_log = float(lens.mean())
    length = lens - mean_log
    mean = both.mean(axis=0) if mode != "raw" else np.zeros(x.shape[-1])
    slope = np.zeros_like(mean)
    if mode == "residual" and length @ length > 1e-12:
        slope = (length @ (both - mean)) / (length @ length)
    return Preparation(mode, mean, slope, mean_log)


def _regularized(moment, ridge):
    scale = np.trace(moment) / len(moment)
    if not scale > np.finfo(float).tiny:
        raise ValueError("vanishing training variation")
    return moment + ridge * scale * np.eye(len(moment))


def _inv_root(moment, ridge):
    s, q = np.linalg.eigh(_regularized(moment, ridge))
    if s.min() <= 0:
        raise ArithmeticError("regularized moment matrix is not positive definite")
    return (q / np.sqrt(s)) @ q.T


def _cca(x, y, global_cca, rank, ridge):
    if global_cca:
        x0 = x - x.mean(axis=(0, 1))
        y0 = y - y.mean(axis=(0, 1))
        target = y0
    else:
        x0 = x - x.mean(axis=1, keepdims=True)
        y0 = y - y.mean(axis=1, keepdims=True)
        target = y
    d = x.shape[2]
    xx, yy, full = [a.reshape(-1, d) for a in (x0, y0, target)]
    count = len(xx)
    a = _inv_root(xx.T @ xx / count, ridge)
    b = _inv_root(full.T @ full / count, ridge)
    u, _, vt = np.linalg.svd(a @ (xx.T @ yy / count) @ b, full_matrices=False)
    return a @ u[:, :rank], b @ vt[:rank].T


def direct_matrix(x, y, *, ridge=1.0, orthogonal=False):
    """Readout maximizing the regularized signal-to-RMS proxy, for A = I."""
    x, y = _array(x, 3), _array(y, 3)
    if not (math.isfinite(ridge) and ridge > 0) or x.shape != y.shape:
        raise ValueError("require equal pools and positive ridge")
    moments = np.stack([winner_moments(row) for row in x])
    flat = y.reshape(-1, y.shape[2])
    d = flat.T @ moments.reshape(flat.shape) / len(y)
    if orthogonal:
        u, _, vt = np.linalg.svd(d, full_matrices=False)
        return u @ vt
    sy = flat.T @ flat / len(flat)
    return np.linalg.solve(_regularized(sy, ridge), d)


@dataclass(frozen=True)
class ContrastMark:
    preparation: Preparation
    encoder: np.ndarray
    readout: np.ndarray

    @property
    def key_dim(self):
        return self.encoder.shape[1]

    def proposed(self, x, lengths):
        return self.preparation.apply(x, lengths) @ self.encoder

    def observed(self, x, lengths):
        return _unit(self.preparation.apply(x, lengths) @ self.readout)

    def choose(self, proposals, lengths, keys):
        x, key = _array(proposals, 3), _array(keys, 2)
        if key.shape != (len(x), self.key_dim):
            raise ValueError("unexpected key dimensions")
        a = self.proposed(x, lengths)
        return np.einsum("ikd,id->ik", a, key).argmax(axis=1)

    def pvalue(self, observations, lengths, keys):
        y, key = _array(observations, 2), _array(keys, 2)
        if key.shape != (len(y), self.key_dim):
            raise ValueError("unexpected key dimensions")
        u = self.observed(y, lengths)
        if np.any(np.linalg.norm(u, axis=-1) < 0.5):
            return 1.0
        return float(ndtr(-np.sum(u * key) / np.sqrt(len(u))))


def fit(english, translated, length_en, length_de, method="direct", *, ridge=1.0, rank=16):
    """Fit once using paired training pools, with no access to the working key."""
    x, y = _array(english, 3), _array(translated, 3)
    if x.shape != y.shape or not 2 <= x.shape[1] <= 4:
        raise ValueError("require aligned [groups, 2-4 variants, dimensions] pools")
    if method not in METHODS or not math.isfinite(ridge) or ridge <= 0 or index(rank) < 1:
        raise ValueError("invalid method, ridge, or rank")
    lx = _lengths(length_en, x.shape[:2])
    ly = _lengths(length_de, y.shape[:2])
    if method in ("direct_mono", "cca_mono"):
        y, ly, length_de = x, lx, length_en
    mode = {"raw": "raw", "center": "center", "length": "length",
            "direct_center": "center"}.get(method, "residual")
    prep = _prepare(x, y, lx, ly, mode)
    x, y = prep.apply(x, length_en), prep.apply(y, length_de)
    a = b = np.eye(x.shape[-1])
    if method.startswith("cca"):
        a, b = _cca(x, y, method == "cca_global", rank, ridge)
    elif method.startswith("direct") or method == "orthogonal":
        b = direct_matrix(x, y, ridge=ridge, orthogonal=method == "orthogonal")
    return ContrastMark(prep, a, b)
