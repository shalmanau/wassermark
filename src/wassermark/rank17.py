"""One-sided U6 assignment ranks with a dictionary-wide correction.

A fixed book requires a uniform unmarked order conditional on the item set.
A fresh, independent Gaussian book also works for a fixed arbitrary input.
An author-selected order and a reused key do not imply either null model.
"""

from __future__ import annotations

from math import factorial

import numpy as np

from .conditional import _exact_linear
from .fractional import represent
from .payload import _small_orders, basis


_COUNT = 17
_LENGTHS = (8, 9, 10, 11, 12)


def _partial(tables, rows, columns):
    """Sum every bijective assignment between two small index sets."""
    selected = columns[_small_orders(len(rows))]
    return tables[:, rows, selected].sum(axis=-1)


def _upper(tables, threshold):
    """Rank over permutations of the alternating classes and their exchange."""
    m = tables.shape[1]
    even, odd = np.arange(0, m, 2), np.arange(1, m, 2)
    pairs = ((even, odd), (odd, even)) if m % 2 == 0 else ((even, odd),)
    counts = np.zeros(len(tables), dtype=np.int64)
    for a, b in pairs:
        left = _partial(tables, even, a)
        right = np.sort(_partial(tables, odd, b), axis=1)
        for k, sorted_sums in enumerate(right):
            lower = np.searchsorted(sorted_sums, threshold[k] - left[k])
            counts[k] += (len(sorted_sums) - lower).sum()
    return counts, len(pairs) * factorial(len(even)) * factorial(len(odd))


def _rank(tables):
    m = tables.shape[1]
    target = np.trace(tables, axis1=1, axis2=2)
    scale = np.maximum(1., np.maximum(np.abs(target), np.max(np.abs(tables), axis=(1, 2))))
    eps = 128 * m * np.finfo(float).eps * scale
    if not np.isfinite(scale).all():
        raise ValueError("nonfinite assignment costs")
    full = np.ones(len(tables), dtype=bool)
    if m <= 9:
        # Fixed block-preserving permutations are a *subset* of the full group.
        # Witnesses above the diagonal certify only non-rejection, never a hit.
        size = factorial(m)
        a, b = np.arange(m//2), np.arange(m//2, m)
        left = _partial(tables, a, a)
        right = _partial(tables, b, b)
        witness = (left[:, :, None] + right[:, None, :]) > (target+eps)[:, None, None]
        full = witness.sum(axis=(1, 2)) <= size // (100 * _COUNT)
        counts = np.full(len(tables), size, dtype=np.int64)
        for k in np.flatnonzero(full):
            counts[k] = _exact_linear(tables[k], 1., target[k]-eps[k])
    else:
        counts, size = _upper(tables, target-eps)
    if np.any((counts < 1) | (counts > size)):
        raise ArithmeticError("the observed assignment must belong to its own permutation group")
    return np.minimum(1., _COUNT * (counts / size)), full


def ranks_for_book(x, book) -> tuple[np.ndarray, np.ndarray]:
    """Return (adjusted p-values, completed flags) for a 17 x 6 x d book.

    x contains the received m x d item embeddings in visible order. At m=8
    and 9 the reference set consists of all permutations. At m=10, 11, 12
    it permits permutations within alternating classes, plus an exchange of
    the classes when m is even. Lengths 8, 10 and 11 are experimental.
    Near ties count in the upper tail. Every p already includes the factor 17.

    If full[k] is False, p[k]=1 is a sentinel. Only p[k] > 0.01 is certified.
    The minimum over all 17 entries is usable at any threshold <= 0.01.
    A tie for an accepted minimum must not silently select the first word.
    Invalid shapes and deficient row rank raise ValueError.
    """
    raw = np.asarray(x)
    g = np.asarray(book, dtype=np.float64)
    if raw.ndim != 2 or len(raw) not in _LENGTHS or raw.dtype.kind not in "iuf":
        raise ValueError(f"expected a real embedding matrix with length in {_LENGTHS}")
    if g.shape != (_COUNT, 6, raw.shape[1]) or not np.isfinite(g).all():
        raise ValueError("expected 17 finite six-anchor templates matching the embeddings")
    # Match the sender's sort before the SVD, including the original dtype.
    order = np.array(sorted(range(len(raw)), key=lambda i: raw[i].tobytes()))
    u = represent(raw[order], "U")
    if u is None:
        raise ValueError("the received item vectors do not have full row rank")
    field = u[order.argsort()] @ g.transpose(0, 2, 1)
    return _rank(basis(len(raw)) @ field.transpose(0, 2, 1))
