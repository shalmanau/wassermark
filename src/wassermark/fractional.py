"""Positioning independent items in a continuous field on a unit interval.

Both marking and reading depend only on the current rows and a common K by d
matrix. Under a fresh independent Gaussian key the read statistic is normal
for every fixed, admissible input. No claim is made for adversarial inputs
chosen with the key. See research/fractional/PROTOCOL.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr

from .edges import frame


def position_map(count, anchors, shape="linear"):
    """Build unit rows. 'left' reproduces SemField's block index convention."""
    m, k = index(count), index(anchors)
    if m < 2 or k < 2:
        raise ValueError("need at least two items and two anchors")
    j = np.arange(m)
    result = np.zeros((m, k), dtype=float)
    if shape == "linear":
        # Compute intervals using integers to avoid numerical ambiguity at knots.
        left, offset = np.divmod((2 * j + 1) * (k - 1), 2 * m)
        result[j, left] = 2 * m - offset
        result[j, left + 1] = offset
        result /= np.linalg.norm(result, axis=1, keepdims=True)
    elif shape == "step":
        result[j, ((2 * j + 1) * k) // (2 * m)] = 1.0
    elif shape == "left":
        result[j, j * min(m, k) // m] = 1.0
    else:
        raise ValueError("unknown position map")
    return result


def represent(x, geometry="U"):
    """Rows for assignment. Geometry U abstains if row rank is insufficient."""
    if geometry == "U":
        return frame(x)
    if geometry != "R":
        raise ValueError("unknown geometry")
    a = np.asarray(x, dtype=float)
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] == 0 or not np.isfinite(a).all():
        raise ValueError("expected finite vectors")
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if np.min(norms) < np.finfo(float).tiny:
        return None
    return a / norms


def _basis(n, key, dim, shape, center):
    g = np.asarray(key, dtype=float)
    if g.ndim != 2 or g.shape[1] != dim or not np.isfinite(g).all():
        raise ValueError("key dimensions must match item embeddings")
    pos = position_map(n, len(g), shape)
    if center:
        pos -= pos.mean(axis=0)
    return g, pos


def place_rows(rows, key, shape="linear"):
    """Place preprocessed rows. Stable original order among tied positions."""
    g, pos = _basis(len(rows), key, rows.shape[1], shape, False)
    scores = (rows @ g.T) @ pos.T
    i, j = linear_sum_assignment(scores, maximize=True)
    order = i[j.argsort()]
    # Without a tie rule the solver's order within identical columns can
    # depend on the scores. Keep the original order in each contiguous band.
    if shape != "linear":
        cuts = np.flatnonzero(np.any(pos[:-1] != pos[1:], axis=1)) + 1
        for group in np.split(order, cuts):
            group.sort()
    return order


def read_rows(rows, key, shape="linear", *, center=True):
    """Normalized linear statistic on already represented rows."""
    g, pos = _basis(len(rows), key, rows.shape[1], shape, center)
    weights = pos.T @ rows
    scale = np.linalg.norm(weights)
    if scale <= 1e-12:
        return None
    return float(np.sum(weights * g) / scale)


@dataclass(frozen=True)
class Detection:
    z: float | None
    pvalue: float
    count: int

    @property
    def abstained(self):
        return self.z is None


def mark(x, key, *, shape="linear", geometry="U"):
    """Return original row indices in the chosen order, or abstain."""
    rows = represent(x, geometry)
    if rows is None:
        return None
    order = place_rows(rows, key, shape)
    if read_rows(rows[order], key, shape) is None:
        return None
    return order


def detect(x, key, *, shape="linear", geometry="U"):
    """No original count, source text, deletion rate or fitting corpus."""
    rows = represent(x, geometry)
    z = None if rows is None else read_rows(rows, key, shape)
    return Detection(z, 1.0 if z is None else float(ndtr(-z)), len(x))
