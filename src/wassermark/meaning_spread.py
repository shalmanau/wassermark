"""One damaged group, with optional resynchronisation after a group indel.

The columns for position i form a b-dimensional subspace spanned by
(x, i*x, L_i(x)), x in the b low dimensions of a binary field. Nonzero
low syndromes of different subspaces are disjoint. The upper, arbitrary
linear maps carry data, so fixing the checks does not fix the payload.
This is a shortened binary-image Hamming construction for prose.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import shake_128

from .meaning_text import SEED, _Profile, _pieces

_KEY = SEED + b"/spread/v1"
HIGH = 112
MAX_GROUPS = 8192
# Irreducible binary polynomials, with leading monomial included.
_POLY = {
    2: 0b111,
    3: 0b1011,
    4: 0b10011,
    5: 0b100101,
    6: 0b1000011,
    7: 0b10000011,
    8: 0x11B,
    9: 0x211,
    10: 0x409,
    11: 0x805,
    12: 0x1053,
    13: 0x201B,
}


def mul(a, b, m):
    """Polynomial product in the announced binary field."""
    v = 0
    f = _POLY[m]
    while b:
        if b & 1:
            v ^= a
        a <<= 1
        if a >> m:
            a ^= f
        b >>= 1
    return v


def _tag(key, data):
    return int.from_bytes(shake_128(key + b"\0" + data).digest(HIGH // 8), "little")


@lru_cache(maxsize=16384)
def _linear(key, b, i):
    return tuple(
        _tag(key, b"column:" + i.to_bytes(4, "little") + bytes((j,))) for j in range(b)
    )


@dataclass(frozen=True)
class Layer:
    n: int
    b: int = 5
    key: bytes = _KEY

    def __post_init__(self):
        if type(self.b) is not int or not 2 <= self.b <= 8:
            raise ValueError("use 2 to 8 bits per group")
        if type(self.n) is not int or not 1 <= self.n <= MAX_GROUPS:
            raise ValueError("unsupported group count")
        m = max(self.b, (self.n - 1).bit_length())
        key = self.key + bytes((self.b,))
        r = m + self.b
        suffix = self.n.to_bytes(4, "little")
        shift = (_tag(key, b"data:" + suffix) << r) | (
            _tag(key, b"shift:" + suffix) & ((1 << r) - 1)
        )
        object.__setattr__(self, "m", m)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "offset", shift)
        object.__setattr__(self, "_prefix", key)

    def column(self, i, x):
        if not x:
            return 0
        high = 0
        v = x
        vectors = _linear(self._prefix, self.b, i)
        while v:
            bit = v & -v
            high ^= vectors[bit.bit_length() - 1]
            v ^= bit
        return x | (mul(i, x, self.m) << self.b) | (high << self.r)

    def value(self, seq):
        if len(seq) != self.n:
            raise ValueError("wrong number of groups")
        v = self.offset
        for i, x in enumerate(seq):
            v ^= self.column(i, x)
        return v

    def locate(self, value):
        """Unique group correction or None. No field inversion is required."""
        check = value & ((1 << self.r) - 1)
        if not check:
            return value, False
        d = check & ((1 << self.b) - 1)
        if d:
            want = check >> self.b
            for i in range(self.n):
                if mul(i, d, self.m) == want:
                    return value ^ self.column(i, d), True

    def resynchronise(self, seq):
        """Yield clean centres at one insertion/deletion in O(n) operations.

        Iterate the gap from left to right. Exactly one received group changes
        its index as the gap moves. For insertion the missing symbol is forced
        by the first check, independently of the gap's position.
        """
        mask = (1 << self.r) - 1
        if len(seq) == self.n - 1:
            v = self.offset
            for j, x in enumerate(seq):
                v ^= self.column(j + 1, x)
            d = v & ((1 << self.b) - 1)
            for i in range(self.n):
                possible = v ^ self.column(i, d)
                if not possible & mask:
                    yield possible
                if i < len(seq):
                    v ^= self.column(i + 1, seq[i]) ^ self.column(i, seq[i])
        elif len(seq) == self.n + 1:
            v = self.offset
            for j, x in enumerate(seq[1:]):
                v ^= self.column(j, x)
            for i in range(len(seq)):
                if not v & mask:
                    yield v
                if i < self.n:
                    v ^= self.column(i, seq[i] ^ seq[i + 1])
        else:
            raise ValueError("wrong gap size")


class LinkProfile(_Profile):
    """Local word transitions, insensitive to case and whitespace."""

    def __init__(self, p, b=5):
        super().__init__(p, True, _KEY)
        self.layer = Layer(p.n, b)
        self.offset = self.layer.offset
        self.mask = (1 << b) - 1

    def _links(self, left, seq, right):
        x = 0
        for word in (*seq, right):
            x ^= shake_128(
                _KEY + b"/pair:" + left.encode() + b"\0" + word.encode()
            ).digest(1)[0]
            left = word
        return x & self.mask

    def _symbol(self, i, v):
        return self.layer.column(i, v)

    def symbols(self):
        p = self.p
        first = 0
        for j in range(1, len(p.tokens)):
            if p.groups[j] != p.groups[first]:
                yield self._links("", p.tokens[first:j], "")
                first = j
        if p.n:
            yield self._links("", p.tokens[first:], "")


@dataclass(frozen=True)
class Reading:
    data: int
    repair: str


def candidates(seq, b, guard, *, sync=True, key=_KEY, exhaustive=False):
    """Substitution has priority, so a valid one-group guarantee survives.

    Additional insertion/deletion hypotheses are fallible. Pass the fixed
    guard *before* admitting a hypothesis. The caller must handle conflicts.
    """
    n = len(seq)
    if not 1 <= n <= MAX_GROUPS:
        return
    layer = Layer(n, b, key)
    mask = (1 << guard) - 1
    plain = layer.locate(layer.value(seq))
    if plain:
        upper = plain[0] >> layer.r
        if not upper & mask:
            yield Reading(upper >> guard, "change" if plain[1] else "clean")
            if not exhaustive:
                return
    if not sync:
        return
    for target, repair in ((n + 1, "missing"), (n - 1, "extra")):
        if not 1 <= target <= MAX_GROUPS:
            continue
        alternate = Layer(target, b, key)
        for value in alternate.resynchronise(seq):
            upper = value >> alternate.r
            if not upper & mask:
                yield Reading(upper >> guard, repair)


def read_fixed(text, bits, guard=10, b=5, *, sync=True):
    """Announced-width probe; with guard=0 this is NOT a detector."""
    if (
        type(bits) is not int
        or type(guard) is not int
        or bits < 1
        or guard < 0
        or bits + guard > HIGH
    ):
        raise ValueError("invalid width")
    p = _pieces(text)
    if not 1 <= p.n <= MAX_GROUPS:
        return
    sequence = tuple(LinkProfile(p, b).symbols())
    readings = {
        r.data & ((1 << bits) - 1): r.repair
        for r in candidates(sequence, b, guard, sync=sync)
    }
    if len(readings) == 1:
        message, repair = next(iter(readings.items()))
        return Reading(message, repair)
