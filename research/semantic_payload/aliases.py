"""S6c. One transmitted pedagogical plan, multiple independently drawn alternatives."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.integrate import quad

from .books import Board, N, Q, SIZE, check_plan, direct_rows
from .channel import Outcome, family_tail, tau


LAYERS = 8
DOMAIN = 221740
POWERS = Q**np.arange(N, dtype=np.int64)


@dataclass(frozen=True)
class GroupBook:
    symbols: np.ndarray
    uniforms: np.ndarray
    independent: bool = True

    def __post_init__(self):
        if (self.symbols.ndim != 3 or self.symbols.shape[2] != N
                or self.uniforms.shape != self.symbols.shape[:2]
                or min(self.uniforms.shape) < 1
                or not np.issubdtype(self.symbols.dtype, np.integer)
                or np.min(self.symbols) < 0 or np.max(self.symbols) >= Q
                or not np.all((0 <= self.uniforms) & (self.uniforms < 1))):
            raise ValueError('invalid group table')
        self.symbols.setflags(write=False)
        self.uniforms.setflags(write=False)

    @property
    def shape(self):
        return self.uniforms.shape

    def own(self, message):
        if not 0 <= message < self.shape[0]:
            raise ValueError('message out of range')
        return self.symbols[message]


@lru_cache(maxsize=3)
def _master(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError('need a nonnegative test seed')
    rng = np.random.default_rng([DOMAIN, seed])
    rows = rng.integers(Q, size=(2**16, LAYERS, N), dtype=np.uint8)
    return GroupBook(rows, rng.random(rows.shape[:2]))


def book(seed, bits, layers=LAYERS):
    """Nested controls. 8-bit value v shares rows with 16-bit value 257*v."""
    if bits not in (8, 16) or layers not in (1, LAYERS):
        raise ValueError('only 8 or 16 bits and 1 or 8 alternatives')
    master = _master(seed)
    if bits == 16 and layers == LAYERS:
        return master
    step = 257 if bits == 8 else 1
    return GroupBook(master.symbols[::step, :layers], master.uniforms[::step, :layers])


def conditional_rs(bits, message, plans, rng):
    """Independent layer shifts conditioned on the entire transmitted group."""
    if not 0 <= message < 2**bits:
        raise ValueError('message out of range')
    base = direct_rows(bits, True)
    shifts = np.stack([check_plan(x) for x in plans])-base[message]
    rows = ((base[:, None, :]+shifts[None, :, :]) % Q).astype(np.uint8)
    return GroupBook(rows, rng.random(rows.shape[:2]), independent=False)


def fast_board(cost):
    """Convolve the 10 histograms with exact int64 arithmetic (sum <= 11**10)."""
    x = np.asarray(cost)
    if (x.shape != (N, Q) or not np.issubdtype(x.dtype, np.integer)
            or np.min(x) < 0 or np.max(x) > 1000):
        raise ValueError('bad role costs')
    x = x.astype(np.int64)
    hist = np.array([1], dtype=np.int64)
    for row in x:
        hist = np.convolve(hist, np.bincount(row))
    if hist.sum() != SIZE:
        raise ArithmeticError('lost plans')
    return Board(x, hist, hist.cumsum()-hist)


def upper_count(grid, plan):
    d = grid.effective(plan)
    return int(grid.previous[d]+grid.counts[d])


def choices(plans, grids):
    """The sender sees candidate plans and the A and B descriptions only."""
    a, b = grids
    if len(a) != len(plans) or len(b) != len(plans) or len(plans) != LAYERS:
        raise ValueError('wrong number of plans')
    count_a = np.array([upper_count(q, p) for q, p in zip(a, plans, strict=True)])
    count_b = np.array([upper_count(q, p) for q, p in zip(b, plans, strict=True)])
    return dict(One=0, Eight=0, A8=int(count_a.argmin()),
                Pair8=int(np.maximum(count_a, count_b).argmin()))


def conditional_outcome(m, layers, alpha, a, h, ties):
    """Average over impostors and ALL priorities, conditional on the true rows."""
    if (type(m) is not int or type(layers) is not int or m < 1 or layers < 1
            or not 1 <= ties <= layers or not 0. <= a < 1. or not 0. < h <= 1.+1.e-12-a):
        raise ValueError('invalid conditional law')
    t = tau(m*layers, alpha)
    r = (m-1)*layers
    b = 1. if alpha == 1. else min(1., max(0., (t-a)/h))
    stopped = (1.-b)**ties*(1.-alpha)**((m-1)/m)
    if b == 0.:
        ok = 0.
    elif r == 0:
        ok = family_tail(ties, b)
    else:
        z = min(1., h/(1.-a))
        if ties == 1:
            fraction = z*b
            integral = b*family_tail(r+1, fraction)/((r+1)*fraction) if fraction else b
        else:
            scale = r*z
            # Keep the peak resolved even in the forced case with a very large tie.
            stretch = max(1./b, scale)
            def density(v):
                u = v/stretch
                x = min(1., z*u)
                if x == 1.:
                    return 0.
                return ties*(1.-u)**(ties-1)*math.exp(r*math.log1p(-x))/stretch
            integral = quad(density, 0., min(50., stretch*b),
                            epsabs=1.e-14, epsrel=1.e-12)[0]
        ok = math.exp(r*math.log1p(-a))*integral
    wrong = 1.-stopped-ok
    if not -1.e-11 <= wrong <= alpha+1.e-11:
        raise ArithmeticError('invalid conditional error')
    return Outcome(ok, max(0., wrong), stopped)


def expected(grid, bits, alpha, plans):
    costs = np.asarray([grid.effective(x) for x in plans])
    distance = int(costs.min())
    return conditional_outcome(2**bits, len(plans), alpha, *grid.rank_interval(distance),
                               int((costs == distance).sum()))


@dataclass(frozen=True)
class Reading:
    message: int
    layer: int
    distance: int
    pvalue: float


def _result(grid, table, i, distance):
    rows = table.uniforms.size
    a, h = grid.rank_interval(distance)
    rank = min(1., a+h*float(table.uniforms.flat[i]))
    p = family_tail(rows, rank) if table.independent else min(1., rows*rank)
    return Reading(int(i//table.shape[1]), int(i % table.shape[1]), int(distance), p)


def scan(grid, table):
    """Full forced response, with an adjusted p-value for optional refusal."""
    v = np.zeros(table.shape, dtype=np.int32)
    for col, row in enumerate(grid.costs):
        v += row[table.symbols[:, :, col]]
    d = int(v.min())
    indices = np.flatnonzero(v == d)
    i = int(indices[np.argmin(table.uniforms.flat[indices])])
    return _result(grid, table, i, d)


def _low_cost(grid, limit):
    """Enumerate possible plan IDs below an integer cutoff. No search in a book."""
    minima = grid.costs.min(axis=1)
    cost = grid.costs-minima[:, None]
    rest = int(limit-minima.sum())
    # Most selective dimensions first. All-zero choices remain available.
    order = np.argsort((cost <= rest).sum(axis=1), kind='stable')
    codes = np.zeros(1, dtype=np.int64)
    spent = np.zeros(1, dtype=np.int64)
    for i in order:
        expanded = spent[:, None]+cost[i]
        j, k = np.nonzero(expanded <= rest)
        codes, spent = codes[j]+POWERS[i]*k, expanded[j, k]
    return codes, spent+int(minima.sum())


class Index:
    """Optional exact threshold index. Full-table fallback on broad boundary ties."""
    def __init__(self, table):
        self.table = table
        ids = table.symbols.reshape(-1, N)@POWERS
        self.row = np.lexsort((table.uniforms.ravel(), ids))
        self.sorted = ids[self.row]

    def read(self, grid, alpha, cap=8192):
        """Return None iff the full scan would refuse. No invented tail estimate."""
        table = self.table
        total = table.uniforms.size
        t = tau(total, alpha) if table.independent else alpha/total
        # Include the boundary bin and guard one extra count for FP roundoff.
        cumulative = grid.counts.cumsum()
        d = min(len(cumulative)-1, int(np.searchsorted(cumulative, t*SIZE+1., side='right')))
        if cumulative[d] > cap:
            hit = scan(grid, table)
            return hit if hit.pvalue <= alpha else None
        codes, spent = _low_cost(grid, d)
        where = np.minimum(np.searchsorted(self.sorted, codes), total-1)
        keep = self.sorted[where] == codes
        if not keep.any():
            return None
        candidate = self.row[where[keep]]
        distance = int(spent[keep].min())
        candidate = candidate[spent[keep] == distance]
        # Lexicographic first row is the lowest-priority copy of any duplicate plan.
        i = int(candidate[np.lexsort((candidate, table.uniforms.flat[candidate]))[0]])
        hit = _result(grid, table, i, distance)
        return hit if hit.pvalue <= alpha else None


@lru_cache(maxsize=2)
def index(seed, bits):
    return Index(book(seed, bits))
