"""S1. Small identifiers in the order of mutually exchangeable items.

The caller supplies independent Gaussian templates for each new list. There
is no text generation here. The receiver knows the payload width and the
templates, but needs neither the original items nor their initial count.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from math import factorial
from operator import index

import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri, stdtr

from .conditional import _exact_linear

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


# S1r. Exact group ranks for paired words. See research/payload/RANK_THEORY.md.

@lru_cache(maxsize=32)
def rank_size(count, variant="auto"):
    m = index(count)
    if not 3 <= m <= 12:
        raise ValueError("the rank pilot supports 3 to 12 items")
    if variant == "full" or (variant == "auto" and (m <= 9 or m % 2)):
        return factorial(m)
    if variant in ("auto", "alternating", "halves") and m % 2 == 0:
        return 2 * factorial(m//2)**2
    raise ValueError("a two-block permutation group requires an even length")


@lru_cache(maxsize=6)
def _small_orders(k):
    if not 2 <= k <= 6:
        raise ValueError("invalid block size")
    arr = np.asarray(list(permutations(range(k))), dtype=np.int16)
    arr.setflags(write=False)
    return arr


def _group_counts(cost, target, eps, variant):
    """Count both tails, including near ties, over two blocks and their swap."""
    m = len(cost)
    ids = np.arange(m)
    a, b = np.split(ids, 2) if variant == "halves" else (ids[::2], ids[1::2])
    table = _small_orders(m//2)
    high = low = 0
    for first, last in ((a, b), (b, a)):
        left = cost[a, first[table]].sum(axis=1)
        right = np.sort(cost[b, last[table]].sum(axis=1))
        high += int((len(right) - np.searchsorted(right, target - eps - left)).sum())
        low += int(np.searchsorted(right, target + eps - left, side="right").sum())
    return high, low


def order_rank(cost, variant="auto"):
    """Descending rank of the diagonal under position permutations, or None.

    Compute both tails to detect exact or numerical ties. The target order
    must belong to both. If another order hits both, abstain conservatively.
    """
    a = np.asarray(cost, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError("need a finite square assignment matrix")
    m = len(a)
    size = rank_size(m, variant)
    target = float(a.trace())
    tol = 128 * m * np.finfo(float).eps * max(1., abs(target), float(np.max(np.abs(a))))
    if size == factorial(m):
        hi = _exact_linear(a, 1., target - tol)
        lo = _exact_linear(-a, 1., -target - tol)
    else:
        hi, lo = _group_counts(a, target, tol, variant)
    if not 1 <= hi <= size or not 1 <= lo <= size or hi + lo <= size:
        raise ArithmeticError("the observed assignment must belong to both tails")
    return hi if hi + lo == size + 1 else None


def _rank_shape(size, bits):
    if index(size) <= 0 or size % 2:
        raise ValueError("need a positive even group order")
    return size // 2, template_count(bits, "paired")


def rank_pvalue(r, size, bits, *, both_nulls=False):
    """Dictionary p-value given the *smaller* of all signed ranks."""
    b, q = _rank_shape(size, bits)
    if not 0 <= index(r) <= b:
        raise ValueError("the minimum signed rank is out of range")
    if both_nulls:
        return min(1., q * r / b)
    if r == b:
        return 1.
    return float(-np.expm1(q * np.log1p(-r/b)))


@lru_cache(maxsize=256)
def rank_cutoff(alpha, size, bits, *, both_nulls=False):
    """Largest acceptable signed rank. Use exact integer comparisons."""
    b, q = _rank_shape(size, bits)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    target = Fraction(str(alpha))
    if both_nulls:
        return int(target * b / q)
    high, low = b, 0
    bound = (target.denominator - target.numerator) * b**q
    while high - low > 1:
        mid = (low + high) // 2
        if (b-mid)**q * target.denominator >= bound:
            low = mid
        else:
            high = mid
    return low


def conditional_rank_rates(ranks, size, bits, alpha, *, both_nulls=False):
    """Conditional rates, averaging independent rivals and random priorities."""
    b, q = _rank_shape(size, bits)
    a = np.asarray(ranks)
    if a.dtype.kind not in "iu" or not a.size or np.any(a < 1) or np.any(a > size):
        raise ValueError("expected integer target ranks from one to the group order")
    a = a.astype(np.int64)
    h = rank_cutoff(alpha, size, bits, both_nulls=both_nulls)
    r = np.minimum(a, size + 1 - a)
    if q == 1:
        selected = np.ones_like(r, dtype=float)
    else:
        remaining = b - r + 1
        with np.errstate(divide="ignore"):
            gap = -np.expm1(q * np.log1p(-1./remaining))
        selected = np.clip((b / q) * (remaining / b)**q * gap, 0., 1.)
    correct = selected * (a <= b)
    opposite = selected * (a > b)
    detection = 1 - (r > h) * (1 - h/b)**(q-1)
    return dict(fer=1-correct, ber=(1-correct+opposite)/2, detect=detection,
                joint=correct * (r <= h))


@dataclass(frozen=True)
class RankReading:
    word: int | None
    rank: int | None
    group_order: int
    pvalue: float
    tied_pairs: int


def decode_ranked(x, templates, bits, priority, *, variant="auto", both_nulls=False):
    """Read paired words by group rank and a precommitted tie priority.

    A smaller priority number wins. Use a fresh independent random permutation
    of 0..q-1. Set both_nulls=True for the additional fixed-key guarantee under
    a uniform, key-independent observed order.
    """
    g = _matrices(templates, bits, "paired", "smooth")
    priority = np.asarray(priority)
    if priority.shape != (len(g),) or not np.array_equal(np.sort(priority), np.arange(len(g))):
        raise ValueError("need one unique priority from 0 to q-1 per template")
    u = vectors(x)
    size = rank_size(len(x), variant)
    refused = RankReading(None, None, size, 1., 0)
    if u is None:
        return refused
    if u.shape[1] != g.shape[2]:
        raise ValueError("template dimension must match embeddings")
    c = basis(len(u))
    fields = u @ g.transpose(0, 2, 1)
    ranks = [order_rank(c @ y.T, variant) for y in fields]
    if None in ranks:
        return refused
    ranks = np.asarray(ranks)
    r = np.minimum(ranks, size + 1 - ranks)
    lo = int(r.min())
    tied = np.flatnonzero(r == lo)
    k = int(tied[priority[tied].argmin()])
    word = k if ranks[k] <= size // 2 else _size(bits) - 1 - k
    pv = rank_pvalue(lo, size, bits, both_nulls=both_nulls)
    return RankReading(word, lo, size, pv, len(tied))


@lru_cache(maxsize=32)
def _spherical_axes(count):
    c = basis(count)
    _, s, vh = np.linalg.svd(c, full_matrices=False)
    rank = int(np.sum(s > np.finfo(float).eps * max(c.shape) * s[0]))
    v = vh[:rank].T
    return v, c @ v, (count-1)*rank


def spherical_scores(fields):
    """Turn directional cosines into marginal N(0,1) scores at a fresh key."""
    t = np.asarray(fields, dtype=float)
    if t.ndim < 2 or t.shape[-2] < 3 or t.shape[-1] != 6 or not np.isfinite(t).all():
        raise ValueError("expected a batch of finite U6 tables of length 3 or more")
    v, c, d = _spherical_axes(t.shape[-2])
    w = (t - t.mean(axis=-2, keepdims=True)) @ v
    scale = np.linalg.norm(w, axis=(-2, -1)) * np.linalg.norm(c)
    if np.any(scale <= 1e-12):
        raise ValueError("undefined zero-radius score")
    cosine = (w * c).sum(axis=(-2, -1)) / scale
    cosine = np.clip(cosine, -1 + np.finfo(float).eps, 1 - np.finfo(float).eps)
    student = cosine * np.sqrt((d-1) / (1 - cosine*cosine))
    tail = np.maximum(stdtr(d-1, -np.abs(student)), np.finfo(float).tiny)
    return -np.sign(cosine) * ndtri(tail)
