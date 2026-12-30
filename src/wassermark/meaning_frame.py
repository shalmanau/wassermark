"""A self-delimiting code for exact Unicode strings of up to 96 UTF-8 bytes.

The channel consumes low bits first. One canonical frame is assigned per
string. Short alphabets are arithmetic character classes, with a universal
path for arbitrary scalar sequences. This module does not detect a watermark
on its own. See research/meaning_frame/ for lengths and the prefix proof.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from itertools import product
import string

MAX_BYTES = 96
_DEPTH = 800  # common integer scale for canonical code intervals

_EN = string.ascii_lowercase
_RU = "".join(map(chr, range(0x430, 0x450))) + "ё"
_NUM = string.digits
_PUNCT = " " + string.punctuation
_STOPS = " .,!?:;-"
_ASCII = "".join(map(chr, range(32, 127)))
_COMPACT = "".join(map(chr, range(128))) + "".join(map(chr, range(0x400, 0x480)))
_HEX = _NUM + "abcdef", _NUM + "ABCDEF", _NUM + "abcdefABCDEF"

# Byte cost and half-open Unicode scalar range. Surrogates are excluded.
_RANGES = ((1, 0, 0x80), (2, 0x80, 0x800),
           (3, 0x800, 0xD800), (3, 0xE000, 0x10000),
           (4, 0x10000, 0x110000))


def _counts():
    """Number of distinct valid UTF-8 strings of each exact byte length."""
    counts = [1]
    for n in range(1, MAX_BYTES + 1):
        counts.append(sum((hi - lo) * counts[n - cost]
                          for cost, lo, hi in _RANGES if cost <= n))
    return tuple(counts)


_COUNTS = _counts()


def _utf8_rank(text, n):
    """Count all earlier scalar prefixes with a suffix filling the byte budget."""
    rank = 0
    for point in map(ord, text):
        for cost, lo, hi in _RANGES:
            if point >= hi:
                rank += (hi - lo) * _COUNTS[n - cost]
            else:
                n -= cost
                rank += (point - lo) * _COUNTS[n]
                break
    return rank


def _utf8_unrank(rank, n):
    result = []
    while n:
        for cost, lo, hi in _RANGES:
            if cost > n:
                raise ArithmeticError("UTF-8 rank exceeds its byte class")
            block = (hi - lo) * _COUNTS[n - cost]
            if rank >= block:
                rank -= block
            else:
                n -= cost
                offset, rank = divmod(rank, _COUNTS[n])
                result.append(chr(lo + offset))
                break
        else:
            raise ArithmeticError("UTF-8 rank outside the scalar ranges")
    return "".join(result)


@dataclass(frozen=True, slots=True)
class _Class:
    width: int
    count: int
    size: int
    kind: str
    first: str = ""
    tail: str = ""

    def rank(self, text):
        if self.kind == "utf8":
            return _utf8_rank(text, self.size)
        if self.kind == "scalar":
            return ord(text)
        if not self.size:
            return 0
        value = self.first.find(text[0])
        if value < 0:
            return None
        for c in text[1:]:
            index = self.tail.find(c)
            if index < 0:
                return None
            value = value * len(self.tail) + index
        return value

    def unrank(self, rank):
        if self.kind == "utf8":
            return _utf8_unrank(rank, self.size)
        if self.kind == "scalar":
            return None if 0xD800 <= rank < 0xE000 else chr(rank)
        if not self.size:
            return ""
        chars = []
        for _ in range(self.size - 1):
            rank, index = divmod(rank, len(self.tail))
            chars.append(self.tail[index])
        chars.append(self.first[rank])
        return "".join(reversed(chars))


def _letters(width, first, tail="", n=1):
    return _Class(width, len(first) * len(tail) ** (n - 1), n, "letters", first, tail)


def _short():
    yield _Class(10, 1, 0, "empty")
    yield _letters(6, _NUM)
    yield _letters(8, _EN + _RU)
    yield _letters(9, (_EN + _RU).upper())
    # All ordered pairs of the 128 letters and digits, in disjoint rectangles.
    groups = (_NUM, _EN, _RU, _EN.upper(), _RU.upper())
    for first, last in product(groups, repeat=2):
        if first == last == _NUM:
            width = 12
        elif first.lower() == last.lower():
            width = 14 if first.islower() and last.islower() else 15
        else:
            width = 16
        yield _letters(width, first, last, 2)


def _overhead(n):
    # The length of an Elias gamma word. The class itself conveys the length.
    return n.bit_length() * 2 - 1


def _series(alphabet, fee, *, first=None, start=3, skip=None):
    first = first or alphabet
    for n in range(start, MAX_BYTES + 1):
        if n == skip:
            continue
        count = len(first) * len(alphabet) ** (n - 1)
        width = (count - 1).bit_length() + fee + _overhead(n - start + 1)
        yield _Class(width, count, n, "letters", first, alphabet)


def _general():
    yield from _series(_NUM, 6)
    for lower in (_EN, _RU):
        upper = lower.upper()
        yield from _series(lower + " ", 6)
        yield from _series(lower + " ", 8, first=upper)
        yield from _series(upper + " ", 8)
        yield from _series(lower + upper + _NUM + " ", 9)
        yield from _series(lower + _STOPS, 11, first=lower + upper + _STOPS)
    for alphabet in _HEX:
        mixed = len(alphabet) > 16
        yield _letters(81 if mixed else 72, alphabet, alphabet, 16)
        yield from _series(alphabet, 12 if mixed else 11, skip=16)
    yield _letters(14, _PUNCT)
    yield _Class(30, 0x110000, 1, "scalar")
    # Every singleton in these two alphabets already has a shorter class.
    yield from _series(_ASCII, 10, start=1, skip=1)
    yield from _series(_ASCII + _RU + _RU.upper(), 10, start=1, skip=1)
    yield from _series(_COMPACT, 11, start=1)
    for n in range(1, MAX_BYTES + 1):
        count = _COUNTS[n]
        yield _Class((count - 1).bit_length() + 10 + _overhead(n), count, n, "utf8")


def _catalogue():
    """Assign consecutive canonical words to whole classes, never to a phrase list."""
    records = []
    by_chars = [[] for _ in range(MAX_BYTES + 1)]
    by_bytes = [None] * (MAX_BYTES + 1)
    boundary = 1 << (_DEPTH - 4)
    for start, end, classes in ((0, boundary, _general()), (boundary, 1 << _DEPTH, _short())):
        for spec in sorted(classes, key=lambda a: a.width):
            if spec.width > _DEPTH:
                raise ArithmeticError("frame width exceeds design limit")
            step = 1 << (_DEPTH - spec.width)
            if start % step or start + spec.count * step > end:
                raise ArithmeticError("prefix code exceeds allocation")
            record = start, spec
            records.append(record)
            if spec.kind == "utf8":
                by_bytes[spec.size] = record
            else:
                by_chars[spec.size].append(record)
            start += spec.count * step
    groups = tuple(tuple(sorted(row, key=lambda x: x[1].width)) for row in by_chars)
    return tuple(records), tuple(p for p, _ in records), groups, tuple(by_bytes)


_RECORDS, _STARTS, _BY_CHARS, _BY_BYTES = _catalogue()
MAX_WIDTH = max(a.width for _, a in _BY_BYTES[1:])


def _reverse(value, width):
    """Canonical code words are high-bit first, the text channel low-bit first."""
    return int(f"{value:0{width}b}"[::-1], 2)


def _pack(start, spec, rank):
    value = (start >> (_DEPTH - spec.width)) + rank
    return _reverse(value, spec.width), spec.width


def serialize(text: str) -> tuple[int, int]:
    """Return the integer frame and its exact width. No Unicode normalization."""
    if not isinstance(text, str):
        raise TypeError("expected a Unicode string")
    if len(text) > MAX_BYTES or (size := len(text.encode("utf-8"))) > MAX_BYTES:
        raise ValueError(f"expected at most {MAX_BYTES} bytes of UTF-8")
    fallback = _BY_BYTES[size]
    for start, spec in _BY_CHARS[len(text)]:
        if fallback is not None and spec.width > fallback[1].width:
            break
        rank = spec.rank(text)
        if rank is not None:
            return _pack(start, spec, rank)
    start, spec = fallback
    return _pack(start, spec, _utf8_rank(text, size))


def deserialize(value: int, width: int) -> str | None:
    """Read one canonical prefix. Ignore spare high bits. Reject truncations."""
    if (type(value) is not int or type(width) is not int or value < 0
            or width < 0 or value.bit_length() > width):
        raise ValueError("invalid bit string")
    if width < 6:
        return None
    take = min(width, MAX_WIDTH)
    prefix = _reverse(value & ((1 << take) - 1), take) << (_DEPTH - take)
    start, spec = _RECORDS[bisect_right(_STARTS, prefix) - 1]
    if spec.width > take:
        return None
    rank = (prefix - start) >> (_DEPTH - spec.width)
    if rank >= spec.count:
        return None
    text = spec.unrank(rank)
    if text is None or len(text.encode("utf-8")) > MAX_BYTES:
        return None
    # Reject duplicate representations and frames outside their canonical class.
    if serialize(text) != (value & ((1 << spec.width) - 1), spec.width):
        return None
    return text
