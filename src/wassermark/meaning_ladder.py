"""Nested parity tests for unordered groups. One blind reader for three levels.

Each colour is either absent (0) or has an injective odd marker. The XOR
of two distinct nonzero markers is even and nonzero. The marker dispatches
an observed change to one of clean/single/double, without a mode field.
The sender can spend 0, 7 or 14 extra bits to make these repairs possible.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from importlib.resources import files
from .meaning_rank import Ranked
from .meaning_text import _pieces
from .meaning_spread import LinkProfile
from .meaning_sparse import Found
from hashlib import shake_128

from .meaning_orbit import BITS, SIZE, CHECK, LOW, multiply
from .meaning_text import SEED

GUARD = 10
PAYLOAD = 96
KEY = SEED + b"/ladder205"


def _number(field, k):
    return int.from_bytes(shake_128(KEY + field).digest((k + 7) // 8), "little") % (
        1 << k
    )


def _build():
    # The marker is intentionally nonlinear in x. A linear copy of x
    # would make some offset targets impossible at the next level.
    alphabet = sorted(
        range(1, 1 << GUARD, 2),
        key=lambda k: _number(b"permutation" + k.to_bytes(2, "little"), 64),
    )
    out = [0]
    for x in range(1, SIZE):
        column = x | (multiply(multiply(x, x), x) << BITS)
        out.append(
            alphabet[x - 1]
            | (column << GUARD)
            | (_number(b"data" + bytes((x,)), PAYLOAD) << (CHECK + GUARD))
        )
    return tuple(out)


COLUMNS = _build()
SHIFT = _number(b"offset", PAYLOAD + GUARD + CHECK)


def _double():
    errors = {}
    for x in range(1, SIZE):
        for y in range(1, x):
            delta = COLUMNS[x] ^ COLUMNS[y]
            sig = (delta >> GUARD) & LOW
            if sig in errors:
                raise ArithmeticError("nonunique syndrome")
            errors[sig] = delta
    return errors


DOUBLES = _double()


def fold(symbols):
    v = SHIFT
    for x in symbols:
        v ^= COLUMNS[x]
    return v


def project(v, depth):
    if type(depth) is not int or depth not in (0, 1, 2):
        raise ValueError("supported depths are 0, 1, 2")
    n = GUARD + BITS * depth
    return (v % (1 << n)) | ((v >> (CHECK + GUARD)) << n)


@dataclass(frozen=True)
class Reading:
    data: int
    changed: int


def correct(value):
    flag = value % (1 << GUARD)
    if not flag:
        return Reading(value >> (CHECK + GUARD), 0)
    if flag & 1:
        x = (value >> GUARD) % SIZE
        delta = COLUMNS[x]
        changed = 1
    else:
        delta = DOUBLES.get((value >> GUARD) & LOW)
        if delta is None:
            return
        changed = 2
    centre = value ^ delta
    if not centre % (1 << GUARD):
        return Reading(centre >> (CHECK + GUARD), changed)


# This earlier observation model was selected before the S198 holdout.
EVENTS = frozenset(
    json.loads(files(__package__).joinpath("meaning_ladder.json").read_bytes())
)


class Unordered(LinkProfile):
    """Produce the local charges; there are no positional coefficients here."""

    def __init__(self, p):
        # Avoid Layer's dependence on n. All partitions, even after a
        # deletion, must use exactly the same alphabet and offset.
        from .meaning_text import _Profile

        _Profile.__init__(self, p, True, KEY)
        self.mask = SIZE - 1
        self.observer = Ranked(p, EVENTS)

    def _links(self, left, seq, right):
        return self.observer._links(left, seq, right) & self.mask

    def _symbol(self, i, v):
        return v


def read16(text):
    """A separate prearranged 16-bit format, never an automatic fallback."""
    p = _pieces(text)
    if not p.n:
        return
    got = correct(fold(Unordered(p).symbols()))
    if got is not None:
        return Found(format(got.data & 0xFFFF, "04x"), "U", bool(got.changed))
