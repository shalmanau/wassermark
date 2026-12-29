"""S37, extended only at r=f=4. Keep R10c's established priority and key."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import math

import numpy as np

from wassermark import event_code as ec, event_extra as lex, event_polynomial as rs
from wassermark.combined import LIMIT
from wassermark.event_reader import EventCosts, structured
from wassermark.exercise_reader import CompleteExerciseReader


SHAPE = (4, 12, 4)
Q = ec.EXTENDED
M = rs.SIZES[2]
P = rs.INSERT_PRIME[2]
PAIRS = tuple(combinations(range(6), 2))


def coefficients():
    """Columns are hidden values at t=0,...,5. No dependence on the key."""
    slots = np.arange(M, dtype=np.int64)
    a, b, c = slots % P, slots // P % P, slots // P**2
    return tuple((a + (b + c*t)*t) % P for t in range(6))


def agreement_counts(columns, p):
    """E[mask]: number of ordered distinct messages with exactly this agreement.

    Distinct messages must agree on at most two of the six positions.
    """
    def count(blocks):
        v = np.bincount(blocks)
        return int(v @ (v - 1))

    out = [0]*64
    for i, j in PAIRS:
        out[(1 << i) | (1 << j)] = count(columns[i]*p + columns[j])
    for i, col in enumerate(columns):
        out[1 << i] = count(col) - sum(
            out[(1 << i) | (1 << j)] for j in range(6) if j != i
        )
    m = len(columns[0])
    out[0] = m*(m - 1) - sum(out)
    if min(out) < 0:
        raise ArithmeticError("Invalid pairwise agreement table")
    return tuple(out)


@lru_cache(maxsize=1)
def _production_counts():
    # Every block of p**j consecutive aligned slots projects bijectively
    # onto any j distinct positions, j=1,2. A final partial block is injective.
    def raw(bins):
        k, rem = divmod(M, bins)
        return bins*k*(k - 1) + 2*k*rem

    exact2 = raw(P**2)
    exact1 = raw(P) - 5*exact2
    exact0 = M*(M - 1) - 6*exact1 - 15*exact2
    counts = (exact0, exact1, exact2, 0, 0, 0, 0)
    return tuple(counts[i.bit_count()] for i in range(64))


def signature(rows):
    """Keep only column-wise equalities, encoded by order of first appearance."""
    maps = [{}, {}, {}]
    return tuple(tuple(tab.setdefault(x, len(tab)) for tab, x in zip(maps, row, strict=True))
                 for row in rows)


def _compatible(a, b):
    return all(x != y for x, y in zip(a, b, strict=True))


def _orientations(rows):
    """Order the two pairs by the first visible row and orient both pairs."""
    for j in range(1, 4):
        a, b = rows[0], rows[j]
        c, d = (row for i, row in enumerate(rows) if i not in (0, j))
        if _compatible(a, b) and _compatible(c, d):
            for x, y in ((a, b), (b, a)):
                for z, w in ((c, d), (d, c)):
                    if _compatible(x, w) and _compatible(y, z):
                        yield sum((u == v) << i for i, (u, v) in
                                  enumerate(zip(x+y, z+w, strict=True)))


def probabilities(rows, q, m, counts):
    """Return exact P(one hit) and P(two hits) in the extra pair search alone."""
    rows = tuple(dict.fromkeys(rows))
    options = sum(_compatible(*pair) for pair in combinations(rows, 2))
    expected = Fraction(2*options*m, math.perm(q, 2)**3)
    conflict = Fraction()
    if len(rows) == 4:
        denominator = math.prod(math.perm(q, len(set(col))) for col in zip(*rows, strict=True))
        conflict = Fraction(sum(counts[mask] for mask in _orientations(rows)), denominator)
    return expected - 2*conflict, conflict


@lru_cache(maxsize=4096)
def _price(sig):
    return probabilities(sig, Q, M, _production_counts())[0]


def extra_price(rows):
    """Public fee in addition to full_plan, exact before rounding."""
    return _price(signature(rows)) if ec.shape(rows) == SHAPE else Fraction()


def _total(base, rows):
    """Use only the public R10c fee and the visible equality pattern."""
    extra = extra_price(rows)
    return ec._up(Fraction.from_float(base) + extra) if extra else base


def _unique(code, rows, fee):
    slots = set(code._exact(rows, 2))
    if len(slots) != 1:
        return ec.EventResult(False, 0, None, 1., "conflict" if slots else "outside", 12)
    data = ec.extract_bytes(slots.pop())
    value = int.from_bytes(data, "big") if data is not None else None
    return ec.EventResult(True, 8*len(data or b""), value, fee,
                          "presence" if data is None else "payload", 12, 2, 0)


def read(code, rows, *, alpha=.001):
    """Standalone S26b + S37 for a variable-size public profile."""
    if code.version != "insert" or code.fixed is not None:
        raise ValueError("Use variable-size S26b only")
    rows = ec._check(rows, Q)
    old = code.read(rows, alpha=alpha)
    if ec.shape(rows) != SHAPE:
        return old
    base = ec.full_plan(*SHAPE)[2]
    fee = _total(base, rows)
    if fee > alpha or fee == base or old.detected:
        return old
    return _unique(code, rows, fee)


class OverflowReader(CompleteExerciseReader):
    """Research wrapper. No change to R10c, its public routing or its key."""
    def _after(self, text, base):
        if not isinstance(base.costs, EventCosts):
            return base
        rows = lex.extract(text)
        if ec.shape(rows) != SHAPE:
            return base
        fee = _total(base.costs.events, rows)
        costs = replace(base.costs, events=fee)
        if costs.total > LIMIT or fee == base.costs.events or base.structured:
            return base
        hit = _unique(self.events, rows, fee)
        return structured(costs, hit, "events") if hit.detected else base

    def evaluate(self, text):
        return self._after(text, super().evaluate(text))
