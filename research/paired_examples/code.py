"""S16. Select an unordered pair of consistent calculations and read from facts."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
from math import isqrt, comb
import secrets

import numpy as np

from research.semantic_examples.quantity import mentions
from research.semantic_examples.worlds import Domain

N = 1 << 15
P = 536_854_517
L = 1 + 256 + 65_536
DOMAINS = (
    Domain("train", range(5, 69), range(5, 2561, 5), ("speed", "time", "length"),
           ("m/s", "seconds", "meters")),
    Domain("pump", range(3, 131), range(1, 257), ("flow", "time", "volume"),
           ("L/min", "minutes", "liters"), (1, 60, 1)),
    Domain("heater", range(5, 2561, 5), range(1, 65), ("power", "time", "energy"),
           ("W", "hours", "Wh"), (1, 3600, 1)),
)
MAX_COMBINATIONS = 15_000
MODES = ("S16", "Full", "Inputs")


@dataclass(frozen=True)
class Affine:
    a: int
    b: int

    def __post_init__(self):
        if not (type(self.a) is int and type(self.b) is int and 0 < self.a < P and 0 <= self.b < P):
            raise ValueError("Invalid pair of coefficients")

    def index(self, slot):
        if type(slot) is not int or not 0 <= slot < L:
            raise ValueError("Unknown slot")
        return (slot-self.b)*pow(self.a, -1, P) % P

    def read(self, index):
        if not 0 <= index < P:
            raise ValueError("Rank outside the catalog")
        return (self.a*index+self.b) % P


def key(seed=None):
    if seed is None:
        return tuple(Affine(1+secrets.randbelow(P-1), secrets.randbelow(P)) for _ in DOMAINS)
    rng = np.random.default_rng(seed)
    return tuple(Affine(int(rng.integers(1,P)), int(rng.integers(P))) for _ in DOMAINS)


def rank(i, j):
    if i > j:
        i, j = j, i
    if not 0 <= i < j < N:
        raise ValueError("Need two distinct stages")
    return j*(j-1)//2+i


def unrank(index):
    if type(index) is not int or not 0 <= index < P:
        raise ValueError("Rank outside the catalog")
    j = (1+isqrt(1+8*index))//2
    return index-j*(j-1)//2, j


def slot(bits=0, value=None):
    if type(bits) is not int or bits not in (0, 8, 16):
        raise ValueError("Only 0, 8, 16 are supported")
    if bits == 0 and value is None:
        return 0
    if bits == 0 or type(value) is not int or not 0 <= value < 1<<bits:
        raise ValueError("Payload does not fit the specified width")
    return (1 if bits == 8 else 257) + value


def payload(code):
    if type(code) is not int or not 0 <= code < L:
        raise ValueError("Unassigned")
    if code == 0:
        return 0, None
    return (8, code-1) if code <= 256 else (16, code-257)


def select(d, keys, bits=0, value=None):
    if type(d) is not int or not 0 <= d < len(DOMAINS):
        raise ValueError("Unsupported family")
    return unrank(keys[d].index(slot(bits, value)))


def stage(domain, x, y):
    if x not in domain.x or y not in domain.y:
        return None
    return int(domain.x.index(x)*len(domain.y)+domain.y.index(y))


def recover(domain, x, y, z):
    """Fill one missing value of a valid product; every division must be exact."""
    if x is None:
        if not y or z % y:
            return None
        x = z // y
    elif y is None:
        if not x or z % x:
            return None
        y = z // x
    elif z is not None and x*y != z:
        return None
    return stage(domain, x, y)


def fives(domain, values):
    """Each of three sorted tuples has one or two observations, total five."""
    row = list(product(*values))
    for triple in row:
        x, y, z = triple
        if x*y != z:
            continue
        i = stage(domain, x, y)
        if i is None:
            continue
        leftover = [None if len(a) == 1 else a[1] if a[0] == v else a[0]
                    for a, v in zip(values, triple, strict=True)]
        j = recover(domain, *leftover)
        if j is not None and j != i:
            return rank(i, j)
    return None


def group(domain, facts):
    """Retain multiplicity up to two, the maximum that any scenario can need."""
    counts = [Counter() for _ in range(3)]
    for tag, value in facts:
        if tag not in domain.tags:
            continue
        k = domain.tags.index(tag)
        if not value > 0 or value % domain.factors[k]:
            continue
        v = int(value // domain.factors[k])
        if (k == 0 and v not in domain.x or k == 1 and v not in domain.y
                or k == 2 and v > domain.x[-1]*domain.y[-1]):
            continue
        if counts[k][v] < 2:
            counts[k][v] += 1
    return counts


def candidates(domain, counts, method="S16", budget=MAX_COMBINATIONS):
    """Return rank -> highest score. Empty on short inputs. None on exhaustion."""
    sizes = [c.total() for c in counts]
    values = tuple(tuple(a.elements()) for a in counts)
    found = {}
    if method == "Inputs":
        if comb(sizes[0], 2)*comb(sizes[1], 2) > budget:
            return None
        for x, u in combinations(values[0], 2):
            for y, v in combinations(values[1], 2):
                for i, j in ((stage(domain,x,y),stage(domain,u,v)),
                             (stage(domain,x,v),stage(domain,u,y))):
                    if i != j:
                        r = rank(i,j)
                        if r < P:
                            found[r] = 4
        return found
    if method not in ("S16", "Full"):
        raise ValueError("Unknown reader")
    sizes2 = [comb(n, 2) for n in sizes]
    if sum(sizes[k]*sizes2[(k+1)%3]*sizes2[(k+2)%3] for k in range(3)) > budget:
        return None
    for only in range(3):
        lengths = [2,2,2]
        lengths[only] = 1
        if any(n < size for n, size in zip(sizes, lengths, strict=True)):
            continue
        groups = [combinations(a,n) for a,n in zip(values,lengths,strict=True)]
        for f in product(*groups):
            r = fives(domain, f)
            if r is None or r >= P or r in found:
                continue
            i, j = unrank(r)
            u, v = domain.values(i)[only], domain.values(j)[only]
            full = counts[only][u] and counts[only][v] >= 1+(u == v)
            if full or method == "S16":
                found[r] = 6 if full else 5
    return found


@dataclass(frozen=True)
class Result:
    detected: bool
    bits: int
    value: int | None
    p: float
    reason: str
    domain: str | None = None
    count: int = 0
    score: int = 0


def assess(rows, keys, *, alpha=.001):
    if len(rows) != len(DOMAINS) or len(keys) != len(DOMAINS):
        raise ValueError("Every family must be included")
    if not 0 < alpha < 1:
        raise ValueError("Invalid risk level")
    if any(row is None for row in rows):
        return Result(False, 0, None, 1., "budget")
    hits = []
    for d, (row, mapping) in enumerate(zip(rows, keys, strict=True)):
        for r, score in row.items():
            code = mapping.read(r)
            if code < L:
                hits.append((score, d, code))
    if not hits:
        return Result(False, 0, None, 1., "unassigned" if any(rows) else "missing")
    score, d, code = max(hits)
    count = sum(s >= score for row in rows for s in row.values())
    p = min(1., count*L/P)
    tied = sum(s == score for s, _, _ in hits) > 1
    if p > alpha or tied:
        return Result(False, 0, None, p, "tie" if tied else "outside", None, count, score)
    bits, value = payload(code)
    return Result(True, bits, value, p, "payload" if bits else "presence",
                  DOMAINS[d].name, count, score)


def facts_from(text):
    return [v for m in mentions(text) for v in m.quantities]


def possible(facts, method="S16"):
    facts = tuple(facts)
    return [candidates(d, group(d, facts), method) for d in DOMAINS]


def read(text, keys, *, alpha=.001, method="S16"):
    return assess(possible(facts_from(text), method), keys, alpha=alpha)
