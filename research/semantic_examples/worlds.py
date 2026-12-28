"""Finite spaces of worked examples. All experiment seeds are public."""
from __future__ import annotations

from dataclasses import dataclass
from operator import mul

import numpy as np


@dataclass(frozen=True)
class Domain:
    name: str
    x: range
    y: range
    tags: tuple[str, str, str]
    display: tuple[str, str, str]
    factors: tuple[int, int, int] = (1, 1, 1)

    def values(self, index: int) -> tuple[int, int, int]:
        if not 0 <= index < len(self.x) * len(self.y):
            raise IndexError(index)
        u, v = divmod(int(index), len(self.y))
        a, b = self.x[u], self.y[v]
        return a, b, a * b

    def quantities(self, index: int) -> tuple[tuple[str, int], ...]:
        """Tags denote common physical units across all domains."""
        return tuple(zip(self.tags, map(mul, self.values(index), self.factors)))


DOMAINS = (
    Domain("rail", range(8, 40), range(20, 656, 5),
           ("speed", "time", "length"), ("m/s", "seconds", "meters")),
    Domain("pump", range(3, 35), range(3, 131),
           ("flow", "time", "volume"), ("L/min", "minutes", "liters"), (1, 60, 1)),
    Domain("power", range(5, 641, 5), range(1, 33),
           ("power", "time", "energy"), ("watts", "hours", "Wh"), (1, 3600, 1)),
    Domain("area", range(20, 84), range(84, 148),
           ("length", "length", "area"), ("meters", "meters", "square meters")),
    Domain("tickets", range(10, 74), range(10, 74),
           ("usd", "count", "usd"), ("dollars", "tickets", "dollars")),
    Domain("bread", range(150, 781, 10), range(6, 70),
           ("mass", "count", "mass"), ("grams", "loaves", "grams")),
)
N = 4096
K = 4
MASK = (1 << N) - 1
PUBLIC = (631371, 631373, 631379)


def book(seed: int) -> tuple[tuple[int, ...], ...]:
    rng = np.random.Generator(np.random.PCG64(seed))
    return tuple(tuple(map(int, rng.choice(N, size=K, replace=False))) for _ in DOMAINS)


def book_mask(entries: tuple[tuple[int, ...], ...]) -> int:
    if len(entries) != len(DOMAINS):
        raise ValueError("incomplete book")
    bits = 0
    for d, group in enumerate(entries):
        if len(set(group)) != K or len(group) != K or not all(0 <= j < N for j in group):
            raise ValueError("invalid rows")
        for index in group:
            bits |= 1 << (d * N + int(index))
    return bits


def describe(bits: int):
    """Yield canonical coordinates of the set bits, ordered by global index."""
    while bits:
        low = bits & -bits
        d, j = divmod(low.bit_length() - 1, N)
        yield DOMAINS[d].name, j
        bits ^= low
