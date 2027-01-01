"""S213. Nested unordered checks with the S205 observer and search."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from math import comb
import re

from wassermark import meaning_ladder as old
from wassermark.meaning_orbit import BITS, CHECK, SIZE, multiply
from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_sparse import Found
from wassermark.meaning_text import CannotWrite, Encoded, _pieces
from wassermark.meaning_unordered import encode, local_options


def _mask(n):
    return (1 << n) - 1


def fifth(x):
    square = multiply(x, x)
    return multiply(multiply(square, square), x)


@dataclass(frozen=True)
class Profile:
    name: str
    guard: int
    a: int
    b: int
    level0: bool = True
    odd: bool = False  # Reference S205 only.

    @property
    def q(self):
        return 1 << self.a

    @property
    def checks(self):
        return self.guard + self.a + self.b

    def width(self, depth):
        if depth not in (1, 2):
            raise ValueError("the writer uses depths 1 and 2")
        return 16 + self.guard + self.a + (self.b if depth == 2 else 0)

    @property
    def acceptance(self):
        clean = self.q if self.level0 else 1
        return Fraction(
            ((clean + self.q - 1) << self.b) + comb(self.q - 1, 2),
            1 << self.checks,
        )

    def _pack(self, value, x=None):
        """Keep the original guard suffix, shift coordinates and data bits."""
        g = value & _mask(self.guard)
        if x is not None and not self.odd:
            g = (g & ~(SIZE - 1)) | fifth(x)
        a = (value >> old.GUARD) & (self.q - 1)
        b = (value >> (old.GUARD + BITS)) & _mask(self.b)
        data = value >> (old.GUARD + CHECK)
        return (
            g
            | (a << self.guard)
            | (b << (self.guard + self.a))
            | (data << self.checks)
        )

    @cached_property
    def columns(self):
        cols = tuple(self._pack(old.COLUMNS[x], x) for x in range(self.q))
        return cols * (SIZE // self.q)

    @cached_property
    def shift(self):
        return self._pack(old.SHIFT)

    def fold(self, symbols):
        v = self.shift
        for x in symbols:
            v ^= self.columns[x]
        return v

    def _signature(self, value):
        # Full B reuses (A, B) from S205. A shortened B only validates
        # a correction already determined by (A, sum of fifth powers).
        if self.b == BITS:
            return (value >> self.guard) & _mask(self.a + self.b)
        a = (value >> self.guard) & (self.q - 1)
        return a | ((value & (SIZE - 1)) << self.a)

    @cached_property
    def doubles(self):
        result = {}
        for x in range(1, self.q):
            for y in range(1, x):
                delta = self.columns[x] ^ self.columns[y]
                sig = self._signature(delta)
                if sig in result:
                    raise ArithmeticError("ambiguous pair syndrome")
                result[sig] = delta
        return result

    def correct(self, value):
        if self.odd:
            return old.correct(value)
        g = value & _mask(self.guard)
        a = (value >> self.guard) & (self.q - 1)
        if not g:
            if self.level0 or not a:
                return old.Reading(value >> self.checks, 0)
            return
        single = self.columns[a]
        if (single & _mask(self.guard)) == g:
            return old.Reading((value ^ single) >> self.checks, 1)
        delta = self.doubles.get(self._signature(value))
        if delta is not None and not (value ^ delta) & _mask(self.checks):
            return old.Reading((value ^ delta) >> self.checks, 2)

    def read16(self, text):
        p = _pieces(text)
        if p.n:
            got = self.correct(self.fold(old.Unordered(p).symbols()))
            if got is not None:
                return Found(format(got.data & 0xFFFF, "04x"), "U", bool(got.changed))

    def geometry(self, text, bank):
        p = _pieces(text)
        if not p.n or not bank:
            return
        inner = old.Unordered(p)
        return local_options(
            text, bank, p, tuple(inner.symbols()), inner, self.columns, self.fold
        )

    def project(self, value, depth):
        if depth == 2:
            return value
        n = self.width(depth) - 16
        return (value & _mask(n)) | ((value >> self.checks) << n)

    def _candidate(self, text, geometry, message, depth):
        if (self.guard, self.a, self.b) == (10, 7, 7):
            return encode(text, geometry, 16, message, depth, 17, True)

        # S205's depth-2 project is the identity on the whole integer.
        # Prepare the exact n-bit residual first, then feed it to that
        # unmodified engine with a zero XOR target. Nothing is padded.
        n = self.width(depth)
        origin, buckets = geometry
        if depth == 1:
            origin = self.project(origin, depth)
            buckets = [
                [replace(op, step=self.project(op.step, depth)) for op in group]
                for group in buckets
            ]
        state = (origin ^ (message << (n - 16)), buckets)
        return encode(text, state, n - old.GUARD - CHECK, 0, 2, 17, True)

    def send16(self, text, message, bank, *, geometry=None):
        """The S205 decision rule, including the tie in favour of depth 1."""
        if not re.fullmatch(r"[a-f0-9]{4}", message):
            raise CannotWrite("expected four lowercase hexadecimal digits")
        if geometry is None:
            geometry = self.geometry(text, bank)
        if geometry is None:
            return
        offers = []
        risk = ReviewCost(text)
        for depth in (1, 2):
            packet = self._candidate(text, geometry, int(message, 16), depth)
            if packet:
                marked, ops = packet
                result = self.read16(marked)
                if result and result.message == message and not result.corrected:
                    fee = risk.price(ops) - (22 if depth == 2 else 0)
                    offers.append((fee, Encoded(marked, tuple(ops), True, self.width(depth))))
        return min(offers, key=lambda offer: offer[0])[1] if offers else None


S205 = Profile("S205", 10, 7, 7, odd=True)
P10 = Profile("P10", 10, 7, 7)
P9 = Profile("P9", 9, 7, 7)
P10s = Profile("P10s", 10, 7, 6, level0=False)
H10 = Profile("H10", 10, 6, 6)
H9s = Profile("H9s", 9, 6, 7, level0=False)
PROFILES = (S205, P10, P9, P10s, H10, H9s)
