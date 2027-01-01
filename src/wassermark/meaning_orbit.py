"""S194. A blind multiset of sentence colours, with one-group correction.

One symbol is the XOR of local links. Reordering groups changes nothing.
In the binary histogram a group replacement flips at most two bits. The
first and third power sums are standard BCH checks. Zero denotes absence.
No source, edit list, model, order or number of groups enters the reader.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import shake_128

from .meaning_text import SEED, _Profile, _pieces

BITS = 7
SIZE = 1 << BITS
CHECK = 2 * BITS
LOW = (1 << CHECK) - 1
# The final check occupies 14 bits. Higher bits can contain a guard and data.
MAX_EXTRA = 96
_KEY = SEED + b"/multiset/v1"


def multiply(a: int, b: int) -> int:
    """Binary field of order 128, using x^7+x+1."""
    value = 0
    while b:
        if b & 1:
            value ^= a
        b >>= 1
        a <<= 1
        if a & SIZE:
            a ^= SIZE | 3
    return value


def _tag(name):
    return int.from_bytes(
        shake_128(_KEY + b"\0" + name).digest(MAX_EXTRA // 8), "little"
    )


def _column(x):
    if not x:
        return 0
    cube = multiply(multiply(x, x), x)
    return x | (cube << BITS) | (_tag(b"colour:" + bytes((x,))) << CHECK)


COLUMNS = tuple(map(_column, range(SIZE)))
SHIFT = (_tag(b"origin") << CHECK) | (_tag(b"control") & LOW)


@lru_cache(maxsize=1)
def _errors():
    """Sorted pairs include (0, x) for a single deletion or insertion."""
    pairs = {0: 0}
    for y in range(1, SIZE):
        for x in range(y):
            v = COLUMNS[x] ^ COLUMNS[y]
            if v & LOW in pairs:
                raise ArithmeticError("ambiguous colour correction")
            pairs[v & LOW] = v
    return pairs


def correct(value):
    delta = _errors().get(value & LOW)
    if delta is not None:
        return (value ^ delta) >> CHECK, bool(delta)


def _link(left: str, right: str):
    data = left.encode() + b"\0" + right.encode()
    return shake_128(_KEY + b"/pair:" + data).digest(1)[0] & (SIZE - 1)


def colour(tokens):
    v = 0
    left = ""
    for right in tokens:
        v ^= _link(left, right)
        left = right
    return v ^ _link(left, "")


def symbols(p):
    start = 0
    for i in range(1, len(p.tokens)):
        if p.groups[i] != p.groups[start]:
            yield colour(p.tokens[start:i])
            start = i
    if start < len(p.tokens):
        yield colour(p.tokens[start:])


def fold(sequence):
    value = SHIFT
    for s in sequence:
        value ^= COLUMNS[s]
    return value


@dataclass(frozen=True)
class Channel:
    """Fixed side information for a protocol, never dependent on a source.

    A zero guard assumes an announced transmission. Its result alone does
    not establish that a message is present. The guard is public, not a MAC.
    """

    bits: int = 32
    guard: int = 9

    def __post_init__(self):
        if (
            type(self.bits) is not int
            or type(self.guard) is not int
            or self.bits < 1
            or self.guard < 0
            or self.bits + self.guard > MAX_EXTRA
        ):
            raise ValueError("invalid bit budget")

    @property
    def width(self):
        return CHECK + self.bits + self.guard

    def frame(self, payload):
        if type(payload) is not int or not 0 <= payload < (1 << self.bits):
            raise ValueError("payload is outside the announced width")
        return payload << (CHECK + self.guard)

    def decode(self, value):
        raw = correct(value)
        if raw is None:
            return None
        high, changed = raw
        if high & ((1 << self.guard) - 1):
            return None
        return (high >> self.guard) & ((1 << self.bits) - 1), changed

    def read(self, text):
        p = _pieces(text)
        return self.decode(fold(symbols(p))) if p.n else None


class Local(_Profile):
    """For the writer only. Each change affects one local colour by XOR."""

    def __init__(self, p):
        super().__init__(p, True, _KEY)

    def _links(self, left, seq, right):
        v = 0
        for word in (*seq, right):
            v ^= _link(left, word)
            left = word
        return v

    def _symbol(self, i, v):
        return v
