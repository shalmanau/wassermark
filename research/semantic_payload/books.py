"""Fresh semantic books and independently shifted, direct polynomial controls."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .channel import BITS, averaged_rank, cost_histogram, family_tail, hamming

N = 10
Q = 11
SIZE = Q**N
POSITIONS = np.arange(N)
SCHEMES = ('soft', 'direct', 'rs', 'rs_soft')


def dimension(bits):
    if bits not in BITS:
        raise ValueError('unsupported message length')
    k = 1
    while Q**k < 2**bits:
        k += 1
    return k


def check_plan(plan):
    x = np.asarray(plan)
    if x.shape != (N,) or not np.issubdtype(x.dtype, np.integer) or not np.all((0 <= x) & (x < Q)):
        raise ValueError('invalid semantic plan')
    return x.astype(np.int16)


@lru_cache(maxsize=4)
def direct_rows(bits, use_rs):
    """Unshifted table. Coefficient zero holds the least significant digit."""
    k = dimension(bits)
    messages = np.arange(2**bits, dtype=np.int64)
    coeff = messages[:, None]//(Q**np.arange(k))[None, :] % Q
    if use_rs:
        out = (coeff@(POSITIONS[None, :]**np.arange(k)[:, None] % Q)) % Q
    else:
        out = np.pad(coeff, ((0, 0), (0, N-k)))
    out = out.astype(np.int16)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class Book:
    bits: int
    symbols: np.ndarray
    uniforms: np.ndarray

    @property
    def m(self):
        return 2**self.bits


def fresh(bits, rng, *, active=None, plan=None):
    """A plain book, or its conditional law given a single transmitted row."""
    dimension(bits)
    m = 2**bits
    rows = rng.integers(Q, size=(m, N), dtype=np.uint8)
    if (active is None) != (plan is None):
        raise ValueError('supply both index and plan, or neither')
    if active is not None:
        if not 0 <= active < m:
            raise ValueError('invalid index')
        rows[active] = check_plan(plan)
    return Book(bits, rows, rng.random(m))


def shifted(bits, rng, *, use_rs, active=None, plan=None):
    """The conditional shift is unique because the addition is coordinatewise."""
    base = direct_rows(bits, use_rs)
    if (active is None) != (plan is None):
        raise ValueError('supply both index and plan, or neither')
    if active is None:
        shift = rng.integers(Q, size=N)
    else:
        if not 0 <= active < len(base):
            raise ValueError('invalid index')
        shift = check_plan(plan)-base[active]
    return Book(bits, ((base+shift) % Q).astype(np.uint8), rng.random(len(base)))


def conditional(bits, seed, index, plan):
    stream = np.random.SeedSequence([seed, bits, index]).spawn(4)
    rand, iid, enc, rs = [np.random.default_rng(s) for s in stream]
    active = int(rand.integers(2**bits))
    kw = dict(active=active, plan=plan)
    a = fresh(bits, iid, **kw)
    b = shifted(bits, enc, use_rs=False, **kw)
    c = shifted(bits, rs, use_rs=True, **kw)
    return active, dict(soft=a, direct=b, rs=c, rs_soft=c)


@dataclass(frozen=True)
class Board:
    """Fixed-output histogram. Does not read the number, plan or random book."""
    costs: np.ndarray
    counts: np.ndarray
    previous: np.ndarray

    def rank_interval(self, distance):
        return float(self.previous[distance]/SIZE), float(self.counts[distance]/SIZE)

    def effective(self, plan):
        return int(self.costs[POSITIONS, check_plan(plan)].sum())


def board(cost):
    cost = np.asarray(cost)
    if (cost.shape != (N, Q) or not np.issubdtype(cost.dtype, np.integer)
            or np.any(cost < 0) or np.any(cost > 1000)):
        raise ValueError('invalid integer costs')
    hist = np.array(cost_histogram(cost), dtype=np.int64)
    if hist.sum() != SIZE:
        raise ArithmeticError('role mass changed')
    return Board(cost, hist, hist.cumsum()-hist)


def winner(grid, book):
    if book.symbols.shape != (book.m, N) or book.uniforms.shape != (book.m,):
        raise ValueError('wrong book shape')
    values = np.zeros(book.m, dtype=np.int64)
    for i, row in enumerate(grid.costs):
        values += row[book.symbols[:, i]]
    distance = int(values.min())
    best = np.flatnonzero(values == distance)
    j = int(best[np.argmin(book.uniforms[best])])
    return j, distance


def decode(grid, book, method):
    """Output one index and its adjusted p-value for a predeclared method."""
    if method not in SCHEMES:
        raise ValueError('unknown decoder')
    j, distance = winner(grid, book)
    if method == 'direct':
        return (j, book.m/SIZE) if distance == 0 else (None, 1.)
    if method == 'rs' and distance > (N-dimension(book.bits))//2:
        return None, 1.
    a, h = grid.rank_interval(distance)
    rank = min(1., a+h*float(book.uniforms[j]))
    return j, family_tail(book.m, rank) if method == 'soft' else min(1., book.m*rank)


def rs_probability(bits, alpha, errors):
    """Probability of the correct reply inside the guaranteed radius."""
    radius = (N-dimension(bits))//2
    if not 0 <= errors <= N:
        raise ValueError('invalid Hamming distance')
    if errors > radius:
        return 0.
    hist = hamming(N, Q)
    return min(1., max(0., (alpha*SIZE/(2**bits)-sum(hist[:errors]))/hist[errors]))


def iid_probability(grid, bits, alpha, plan):
    distance = grid.effective(plan)
    return averaged_rank(2**bits, alpha, *grid.rank_interval(distance))
