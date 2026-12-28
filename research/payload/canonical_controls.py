"""One-sided fixed-book tests for 17 independent carriers, including a null marker.

Both rank tests condition on a uniformly ordered unmarked set. We only need
decisions up to 1%. A permutation subset provides a deterministic certificate
of non-rejection, never evidence for accepting an identifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import factorial

import numpy as np

from wassermark import live_mark as app
from wassermark.conditional import _exact_linear
from wassermark.fractional import represent
from wassermark.payload import basis, rank_size, _group_counts
from wassermark.semantic import inversion_pvalue


ALPHAS = (0.01, 0.001)
TESTS = ("live", "rank17", "raw17")


@dataclass(frozen=True)
class Hit:
    p: float = 1.0
    code: int = -1
    ambiguous: bool = False
    exact: bool = False

    def accepted(self, alpha):
        if alpha not in ALPHAS:
            raise ValueError("the rank certificates only apply at the two registered thresholds")
        return self.p <= alpha


def from_app(record):
    if not record["detected"]:
        return Hit()
    return Hit(float(record["p"]), app.COUNT - 1 if record["number"] is None else int(record["number"]),
               bool(record["ambiguous"]), bool(record["exact"]))


def pick(values, tail):
    best = int(values.min())
    winners = np.flatnonzero(values == best)
    p = min(1., app.COUNT * tail(best))
    if p > ALPHAS[0]:
        return Hit()
    return Hit(p, int(winners[0]), len(winners) != 1)


def projections(x, book):
    """First row of each template, no polar normalization of the items."""
    y = np.asarray(x, dtype=float)
    y = y / np.linalg.norm(y, axis=1, keepdims=True)
    scores = book[:, 0] @ y.T
    if np.any(np.diff(np.sort(scores, axis=1), axis=1) == 0):
        return None
    return scores


def raw17(x, book):
    scores = projections(x, book)
    if scores is None:
        return Hit()
    n = len(x)
    a, b = np.triu_indices(n, k=1)
    inv = (scores[:, a] > scores[:, b]).sum(axis=1)
    return pick(inv, lambda i: inversion_pvalue(n, i))


def rank_table(x, book):
    """Canonical row order matches the application, then restore visible order."""
    order = np.array(sorted(range(len(x)), key=lambda i: x[i].tobytes()))
    u = represent(x[order], "U")
    if u is None:
        return None
    y = u[order.argsort()] @ book.transpose(0, 2, 1)
    return basis(len(x)) @ y.transpose(0, 2, 1)


@lru_cache(maxsize=2)
def witness(m):
    """Distinct permutations from the exact group. No randomness at test time."""
    rng = np.random.default_rng([38224, m])
    if m == 9:
        rows = rng.permuted(np.broadcast_to(np.arange(m), (4096, m)), axis=1)
    elif m == 12:
        a = rng.permuted(np.broadcast_to(np.arange(6), (6144, 6)), axis=1)
        b = rng.permuted(np.broadcast_to(np.arange(6), (6144, 6)), axis=1)
        switch = rng.integers(2, size=(len(a), 1))
        rows = np.empty((len(a), m), dtype=np.int16)
        rows[:, ::2] = 2*a + switch
        rows[:, 1::2] = 2*b + 1 - switch
    else:
        raise ValueError("S1c considers only lengths 9 and 12")
    rows = np.unique(rows, axis=0)
    if not np.all(np.sort(rows, axis=1) == np.arange(m)):
        raise ArithmeticError("not a permutation")
    if m == 12 and not np.all((rows - np.arange(m)) % 2 == rows[:, :1] % 2):
        raise ArithmeticError("invalid parity exchange")
    indicator = np.zeros((m*m, len(rows)), dtype=float)
    indicator[(np.arange(m)*m + rows), np.arange(len(rows))[:, None]] = 1.0
    if not np.all(indicator.sum(axis=0) == m):
        raise ArithmeticError("not exactly one assignment per position")
    indicator.setflags(write=False)
    return indicator


def ranks(tables, *, prune=True):
    """If the true rank is <= h, return it. Larger values may equal h + 1."""
    batch, m, _ = tables.shape
    size = rank_size(m)
    h = size // (100 * app.COUNT)
    targets = np.trace(tables, axis1=1, axis2=2)
    scale = np.maximum(1., np.maximum(np.abs(targets), np.max(np.abs(tables), axis=(1, 2))))
    eps = 128 * m * np.finfo(float).eps * scale
    if prune:
        subset = tables.reshape(batch, -1) @ witness(m)
        # Keep a generous margin relative to the conservative near-tie rule.
        possible = (subset > (targets + eps)[:, None]).sum(axis=1) <= h
    else:
        possible = np.ones(batch, dtype=bool)
    result = np.full(batch, h+1, dtype=int)
    for j in np.flatnonzero(possible):
        if size == factorial(m):
            result[j] = _exact_linear(tables[j], 1., targets[j]-eps[j])
        else:
            result[j] = _group_counts(tables[j], targets[j], eps[j], "auto")[0]
        if not 1 <= result[j] <= size:
            raise ArithmeticError("observed order absent from its own orbit")
    return result


def rank17(x, book):
    tables = rank_table(x, book)
    if tables is None:
        return Hit()
    return pick(ranks(tables), lambda r: r / rank_size(len(x)))
