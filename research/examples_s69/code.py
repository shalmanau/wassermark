"""S69. A ranked code of unordered sets containing exactly one full pair.

Numbers are 1-based positions in a bank of disjoint pairs, not occurrences
in a sentence. Randomness is needed only for a public rate calculation. This
is a research experiment with reproducible seeds, not authentication.
"""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
import random

import numpy as np


G, P = 59, 127
LETTERS = tuple(x * 256 + y for x in range(97, 123) for y in range(97, 123))
SHORT = {6: 677, 8: 65116}
MODES = {**SHORT, 27: sum(256**i for i in range(3, 9))}
TARGET = (0, 0)


def pack(raw):
    if raw is None:
        return 6, 0
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= 8:
        raise ValueError("use None or 1 to 8 bytes")
    v = int.from_bytes(raw, "big")
    if len(raw) == 1:
        return 8, v
    if len(raw) == 2:
        i = bisect_left(LETTERS, v)
        if i < len(LETTERS) and LETTERS[i] == v:
            return 6, i + 1
        return 8, 256 + v - i
    return 27, sum(256**i for i in range(3, len(raw))) + v


def unpack(k, rank):
    if k not in MODES or not 0 <= rank < MODES[k]:
        raise ValueError("unassigned rank")
    if k == 6:
        return LETTERS[rank-1].to_bytes(2, "big") if rank else None
    if k == 8:
        if rank < 256:
            return bytes((rank,))
        v = rank - 256
        # The ith excluded value displaces all coordinates from LETTERS[i]-i.
        for empty in LETTERS:
            if v < empty:
                break
            v += 1
        return v.to_bytes(2, "big")
    for size in range(3, 9):
        if rank < 256**size:
            return rank.to_bytes(size, "big")
        rank -= 256**size
    raise AssertionError


def cardinality(k, g=G):
    return g * math.comb(g - 1, k - 2) * 2**(k - 2)


def overlap(k, j, r, g=G):
    """Number of possible source k-sets per observation of shape (j,r)."""
    s = j - 2*r
    d = g - r - s
    if min(s, d, r) < 0:
        raise ValueError("invalid orbit")
    if j == k-1:
        return {0: s, 1: 2*d}.get(r, 0)
    if j == k+1:
        return {1: s, 2: 4}.get(r, 0)
    if j == k:
        return {0: s*(s-1), 1: 1+s*(2*d+3), 2: 8*d}.get(r, 0)
    return 0


@lru_cache(maxsize=256)
def price(j, r, long=False):
    return sum((Fraction(count*overlap(k,j,r), cardinality(k))
                for k, count in (MODES if long else SHORT).items()), Fraction())


def shape(values):
    return len(values), sum(x % 2 == 1 and x+1 in values for x in values)


def switch_map(rng):
    # A single permutation of both the matching and its named vertices.
    pairs = list(range(G))
    rng.shuffle(pairs)
    forward, inverse = [0], [0]*(2*G+1)
    for pair in pairs:
        flip = rng.getrandbits(1)
        forward.extend((2*pair+1+flip, 2*pair+2-flip))
    for i, x in enumerate(forward):
        inverse[x] = i
    return tuple(forward), tuple(inverse)


def _options(i):
    x = 2*i+1
    return ((), (x,), (x+1,), (x, x+1))


OPTIONS = tuple(_options(i) for i in range(G))


def _next(state, option):
    s, p, a, b = state
    return (s-(len(option)==1), p-(len(option)==2),
            (a-sum(option)) % P, (b-sum(x*x for x in option)) % P)


class Index:
    """Suffix DP. Short modes use 64-bit counts, optional long mode 96."""

    def __init__(self, long=False):
        self.modes = MODES if long else SHORT
        n = max(self.modes)-2
        upper = max(cardinality(k) for k in range(2, n+3))
        # Also bound the no-full-pair states in the suffix.
        upper = max(upper, max(math.comb(G,k)*2**k for k in range(n+1)))
        assert upper < 2**(96 if long else 64)
        self.lo = np.zeros((G+1,n+1,2,P,P), dtype=np.uint64)
        self.hi = np.zeros(self.lo.shape, dtype=np.uint32) if long else None
        self.lo[G,0,0,0,0] = 1
        for i in range(G-1, -1, -1):
            self.lo[i] = self.lo[i+1]
            if long:
                self.hi[i] = self.hi[i+1]
            for option in OPTIONS[i][1:]:
                to = (i,slice(1,None)) if len(option)==1 else (i,slice(None),1)
                src = (i+1,slice(None,-1)) if len(option)==1 else (i+1,slice(None),0)
                offset = (sum(option), sum(x*x for x in option) % P)
                add = np.roll(self.lo[src], offset, (-2,-1))
                self.lo[to] += add
                if long:
                    self.hi[to] += np.roll(self.hi[src], offset, (-2,-1))
                    self.hi[to] += self.lo[to] < add
        for k, m in self.modes.items():
            if self.total(k) < m:
                raise ValueError(f"unavailable size {k}")

    def count(self, i, state):
        if min(state[:2]) < 0:
            return 0
        key = (i, *state)
        n = int(self.lo[key])
        return n if self.hi is None else n + (int(self.hi[key]) << 64)

    def total(self, k):
        return self.count(0, (k-2, 1, *TARGET))

    def unrank(self, k, rank):
        if k not in self.modes or not 0 <= rank < self.total(k):
            raise ValueError("rank outside code")
        state = (k-2, 1, *TARGET)
        chosen = set()
        for i, options in enumerate(OPTIONS):
            for option in options:
                child = _next(state, option)
                n = self.count(i+1, child)
                if rank < n:
                    state = child
                    chosen.update(option)
                    break
                rank -= n
            else:
                raise AssertionError("incorrect DP")
        assert rank == 0 and not any(state)
        return frozenset(chosen)

    def rank(self, values):
        k, r = shape(values)
        if k not in self.modes or r != 1:
            raise ValueError("invalid shape")
        state = (k-2, 1, *TARGET)
        rank = 0
        for i, options in enumerate(OPTIONS):
            actual = tuple(x for x in options[-1] if x in values)
            for option in options:
                child = _next(state, option)
                if option == actual:
                    state = child
                    break
                rank += self.count(i+1, child)
        if any(state):
            raise ValueError("incorrect sums")
        return rank


def restore(obs, k):
    """Undo one substitution, extra or missed ID. No candidate enumeration."""
    diff = k-len(obs)
    if abs(diff) > 1:
        return None
    a = (TARGET[0]-sum(obs)) % P
    b = (TARGET[1]-sum(x*x for x in obs)) % P
    if diff == 1:
        if b != a*a % P or a in obs or not 1 <= a <= 2*G:
            return None
        out = obs | {a}
    elif diff == -1:
        x = (-a) % P
        if b != (-a*a) % P or x not in obs:
            return None
        out = obs - {x}
    elif a == 0:
        if b:
            return None
        out = obs
    else:
        plus = (b*pow(a,-1,P)) % P
        x = (plus+a)*((P+1)//2) % P
        y = (plus-a)*((P+1)//2) % P
        if y not in obs or x in obs or not 1 <= x <= 2*G:
            return None
        out = (obs - {y}) | {x}
    return out if shape(out) == (k, 1) else None


@dataclass(frozen=True)
class Read:
    raw: bytes | None
    price: Fraction
    recovered: frozenset


class Book:
    def __init__(self, index, seed):
        self.index = index
        self.forward, self.inverse = switch_map(random.Random(seed))

    def write(self, raw):
        k, rank = pack(raw)
        return frozenset(self.forward[x] for x in self.index.unrank(k, rank))

    def read(self, observed):
        values = frozenset(observed)
        if any(not 1 <= x <= 2*G for x in values):
            raise ValueError("unknown label")
        obs = frozenset(self.inverse[x] for x in values)
        matches = []
        for k, m in self.index.modes.items():
            source = restore(obs, k)
            if source is not None and (rank := self.index.rank(source)) < m:
                matches.append(Read(unpack(k,rank), price(*shape(obs), 27 in self.index.modes),
                                    frozenset(self.forward[x] for x in source)))
        if len(matches) > 1:
            raise AssertionError("overlapping neighbourhoods")
        return matches[0] if matches else None
