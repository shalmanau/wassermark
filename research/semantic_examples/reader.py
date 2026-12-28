"""Simultaneously match all 24,576 examples by exact bitset operations."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb

from .quantity import mentions
from .worlds import DOMAINS, K, MASK, N

METHODS = ("Any2", "Inputs", "Bag", "Digits")


def tail(counts: tuple[int, ...], n: int = N, k: int = K) -> Fraction:
    """One-sided joint survival function. Inputs are cardinalities per family."""
    if not 0 <= k <= n or any(not 0 <= c <= n for c in counts):
        raise ValueError("invalid population or counts")
    missed = 1
    for c in counts:
        missed *= comb(n - c, k)
    return 1 - Fraction(missed, comb(n, k) ** len(counts))


@lru_cache(maxsize=1024)
def _calibration(counts: tuple[int, ...]) -> Fraction:
    return tail(counts)


@dataclass(frozen=True)
class Matches:
    pairs: int
    triples: int

    def counts(self, threshold: int) -> tuple[int, ...]:
        if threshold not in (2, 3):
            raise ValueError("threshold")
        bits = self.triples if threshold == 3 else self.pairs
        return tuple(((bits >> (j * N)) & MASK).bit_count() for j in range(len(DOMAINS)))

    def max_level(self, key: int) -> int:
        return 3 if key & self.triples else 2 if key & self.pairs else 0

    def pvalue(self, key: int) -> Fraction:
        level = self.max_level(key)
        return _calibration(self.counts(level)) if level else Fraction(1)


class Matcher:
    """DP prefix state records accessibility of each subset of three roles.

    Within an occurrence, a number can have several unit readings. By updating
    subsets in reverse size order we can consume only one role per occurrence.
    """
    def __init__(self):
        # Positions a,b,c. Index maps to one long Python integer per value.
        self.typed = ({}, {}, {})
        self.plain = ({}, {}, {})
        for d, domain in enumerate(DOMAINS):
            for j in range(N):
                bit = 1 << (d * N + j)
                for key, table in zip(domain.quantities(j), self.typed):
                    table[key] = table.get(key, 0) | bit
                for key, table in zip(domain.values(j), self.plain):
                    table[key] = table.get(key, 0) | bit

    @staticmethod
    def _levels(index, observations) -> tuple[Matches, Matches]:
        a = b = c = ab = ac = bc = abc = 0
        for keys in observations:
            ai = bi = ci = 0
            for key in keys:
                ai |= index[0].get(key, 0)
                bi |= index[1].get(key, 0)
                ci |= index[2].get(key, 0)
            if not (ai or bi or ci):
                continue
            abc |= (ab & ci) | (bc & ai) | (ac & bi)
            ab |= (a & bi) | (b & ai)
            ac |= (a & ci) | (c & ai)
            bc |= (b & ci) | (c & bi)
            a |= ai
            b |= bi
            c |= ci
        return Matches(ab | bc | ac, abc), Matches(ab, 0)

    def match(self, text: str, *, controls: bool = True) -> dict[str, Matches]:
        obs = list(mentions(text))
        any2, inputs = self._levels(self.typed, (z.quantities for z in obs))
        result = {"Any2": any2}
        if controls:
            result["Inputs"] = inputs
            result["Bag"] = self._levels(self.plain, ((z.raw,) for z in obs))[0]
            result["Digits"] = self._levels(self.plain, ((z.raw,) for z in obs if z.digits))[0]
        return result
