"""S1. Small identifiers in the order of mutually exchangeable items.

The caller supplies independent Gaussian templates for each new list. There
is no text generation here. The receiver knows the payload width and the
templates, but needs neither the original items nor their initial count.
"""
from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri

from .fractional import place_rows, position_map, represent


CODES = ("paired", "independent", "signs")
CARRIERS = ("smooth", "step", "left", "trend")


def _size(bits):
    b = index(bits)
    if not 1 <= b <= 8:
        raise ValueError("the experiment supports 1 to 8 bits")
    return 1 << b


def template_count(bits, code="paired"):
    m = _size(bits)
    if code not in CODES:
        raise ValueError("unknown coding scheme")
    return {"paired": m // 2, "independent": m, "signs": index(bits)}[code]


def draw_templates(rng, bits, dimension, *, code="paired", carrier="smooth"):
    """Draw a fresh codebook from a numpy.random.Generator for simulation."""
    if carrier not in CARRIERS or index(dimension) < 1:
        raise ValueError("invalid carrier or dimension")
    anchors = 1 if carrier == "trend" else 6
    return rng.standard_normal((template_count(bits, code), anchors, dimension))


def _matrices(templates, bits, code, carrier):
    g = np.asarray(templates, dtype=float)
    shape = (template_count(bits, code), 1 if carrier == "trend" else 6)
    if carrier not in CARRIERS or g.ndim != 3 or g.shape[:2] != shape:
        raise ValueError("template shape does not match code, carrier and width")
    if not g.shape[-1] or not np.isfinite(g).all():
        raise ValueError("nonfinite or empty templates")
    return g


def _word_field(g, message, bits, code):
    m = _size(bits)
    a = index(message)
    if not 0 <= a < m:
        raise ValueError("message does not fit payload width")
    if code == "independent":
        return g[a]
    if code == "paired":
        return g[a] if a < m // 2 else -g[m - 1 - a]
    signs = 1.0 - 2 * ((a >> np.arange(bits)) & 1)
    return (signs @ g.reshape(bits, -1)).reshape(g.shape[1:]) / np.sqrt(bits)


def vectors(x, carrier="smooth"):
    """Prepare a set once. The result is equivariant in the row order."""
    if carrier not in CARRIERS:
        raise ValueError("unknown carrier")
    if carrier != "trend":
        return represent(x, "R" if carrier == "left" else "U")
    a = represent(x, "R")
    if a is None:
        return None
    n, d = a.shape
    if n - 1 > d:
        return None
    u, s, vt = np.linalg.svd(a - a.mean(axis=0), full_matrices=False)
    if s[n-2] <= max(1e-6 * s[0], np.finfo(float).eps * max(n, d) * np.sqrt(n)):
        return None
    return u[:, :n-1] @ vt[:n-1]


def basis(n, carrier="smooth"):
    if carrier == "trend":
        if index(n) < 2:
            raise ValueError("need at least two rows")
        return (np.arange(n) - (n-1)/2)[:, None]
    shape = "linear" if carrier == "smooth" else carrier
    c = position_map(n, 6, shape)
    return c if carrier == "left" else c - c.mean(axis=0)


def place(rows, field, carrier="smooth"):
    """Input rows must be randomly ordered for the tied-block controls."""
    if carrier == "trend":
        return np.argsort(rows @ field[0], kind="stable")
    return place_rows(rows, field, "linear" if carrier == "smooth" else carrier)


def encode(x, templates, message, bits, *, code="paired", carrier="smooth"):
    g = _matrices(templates, bits, code, carrier)
    field = _word_field(g, message, bits, code)
    rows = vectors(x, carrier)
    if rows is None:
        return None
    if rows.shape[1] != g.shape[2]:
        raise ValueError("template dimension must match embeddings")
    return place(rows, field, carrier)


def probes(rows, templates, carrier="smooth"):
    """All template scores on already prepared rows in observed order."""
    b = basis(len(rows), carrier).T @ rows
    scale = np.linalg.norm(b)
    if scale <= 1e-12:
        return None
    return templates.reshape(len(templates), -1) @ (b.ravel() / scale)


def overall_pvalue(score, bits, code="paired"):
    """Return one p-value for the entire specified dictionary.

    Exact in the independent and paired models under an independent key,
    conservative by a union bound for the signs model.
    """
    q = template_count(bits, code)
    s = np.asarray(score, dtype=float)
    if code == "paired":
        if np.any(s < 0):
            raise ValueError("paired score must be an absolute maximum")
        with np.errstate(divide="ignore"):
            return -np.expm1(q * np.log1p(-2 * ndtr(-s)))
    if code == "independent":
        return -np.expm1(q * log_ndtr(s))
    return np.minimum(1.0, _size(bits) * ndtr(-s))


def cutoff(alpha, bits, code="paired"):
    """Threshold for a test at a total, dictionary-wide false alarm level."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    q = template_count(bits, code)
    if code == "signs":
        return float(-ndtri(alpha / _size(bits)))
    tail = -np.expm1(np.log1p(-alpha) / q)
    return float(-ndtri(tail / 2 if code == "paired" else tail))


@dataclass(frozen=True)
class Decoded:
    word: int | None
    pvalue: float
    score: float | None

    def accepted(self, alpha=.01):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be strictly between zero and one")
        return self.word if self.pvalue <= alpha else None


def from_scores(scores, bits, code="paired"):
    """Read an identifier without rejecting it. Use accepted() to add a test."""
    z = np.asarray(scores, dtype=float)
    if z.shape != (template_count(bits, code),) or not np.isfinite(z).all():
        raise ValueError("need one score per template")
    if code == "paired":
        winner = int(np.abs(z).argmax())
        score = abs(float(z[winner]))
        word = winner if z[winner] >= 0 else _size(bits) - 1 - winner
    elif code == "independent":
        word = int(z.argmax())
        score = float(z[word])
    else:
        word = int(np.dot(z < 0, 1 << np.arange(bits)))
        score = float(np.abs(z).sum() / np.sqrt(bits))
    return Decoded(word, float(overall_pvalue(score, bits, code)), score)


def decode(x, templates, bits, *, code="paired", carrier="smooth"):
    g = _matrices(templates, bits, code, carrier)
    rows = vectors(x, carrier)
    if rows is None:
        return Decoded(None, 1., None)
    if rows.shape[1] != g.shape[2]:
        raise ValueError("template dimension must match embeddings")
    z = probes(rows, g, carrier)
    return Decoded(None, 1., None) if z is None else from_scores(z, bits, code)


def conditional_rates(z, bits, alpha, code="paired", *, noise=None):
    """Integrate unused Gaussian templates, conditional on the true word score.

    For signs, pass a fresh array of standard normals of shape z.shape+(bits,)
    to simulate the projected Gaussian residual. BER is still analytic.
    The conditioning does not permit the sender to search other templates.
    """
    z = np.asarray(z, dtype=float)
    if not np.isfinite(z).all():
        raise ValueError("expected finite true scores")
    q = template_count(bits, code)
    threshold = cutoff(alpha, bits, code)
    if code == "paired":
        unopposed = (1 - 2 * ndtr(-np.abs(z))) ** (q - 1)
        success = (z > 0) * unopposed
        opposite = (z < 0) * unopposed
        # Resolve the zero-probability tie of opposite signs symmetrically.
        success += 0.5 * (z == 0) * unopposed
        opposite += 0.5 * (z == 0) * unopposed
        ber = (1 - success + opposite) / 2
        test = np.abs(z)
    elif code == "independent":
        success = ndtr(z) ** (q - 1)
        ber = (1 - success) * (q / (2 * (q-1)))
        test = z
    else:
        e = np.asarray(noise, dtype=float)
        if e.shape != (*z.shape, bits) or not np.isfinite(e).all():
            raise ValueError("need b residual normals per score")
        zz = z[..., None] / np.sqrt(bits) + (e - e.mean(axis=-1, keepdims=True))
        success = (zz >= 0).all(axis=-1).astype(float)
        ber = (z < 0).astype(float) if bits == 1 else ndtr(-z / np.sqrt(bits-1))
        detect = (np.abs(zz).sum(axis=-1) >= np.sqrt(bits) * threshold).astype(float)
        return dict(fer=1-success, ber=ber, detect=detect, joint=success * detect)
    detect = 1 - (test < threshold) * (1 - alpha) ** ((q - 1) / q)
    return dict(fer=1-success, ber=ber, detect=detect, joint=success * (z >= threshold))
