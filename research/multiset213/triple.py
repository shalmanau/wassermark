"""Finite-alphabet addendum. No change to the article experiment."""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb

from wassermark.meaning_ladder import Reading

from .codec import Profile

T = Profile("T", 10, 6, 7, level0=False)
# The next two columns of the public, fixed S205 data table are unused
# by the 16-bit payload. Reserve them for a third-level acceptance test.
CONTROL = (1 << T.checks) - 1
SUFFIX = 3 << (T.checks + 16)
ACCEPTANCE = T.acceptance + Fraction(comb(T.q - 1, 3), 1 << (T.checks + 2))


@lru_cache(maxsize=1)
def triples():
    table = {}
    for x, y, z in combinations(range(1, T.q), 3):
        delta = T.columns[x] ^ T.columns[y] ^ T.columns[z]
        key = delta & CONTROL
        if key in table or T.correct(delta) is not None:
            raise ArithmeticError("overlapping lower tier or nonunique triple")
        table[key] = delta
    return table


def read_value(value):
    """Correct up to three colour flips when all 25 controls were set."""
    found = T.correct(value)
    if found is not None:
        return Reading(found.data & 0xFFFF, found.changed)
    delta = triples().get(value & CONTROL)
    if delta is not None and not (value ^ delta) & SUFFIX:
        return Reading(((value ^ delta) >> T.checks) & 0xFFFF, 3)
