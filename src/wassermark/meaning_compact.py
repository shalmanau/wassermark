"""Prefix codes for short Russian messages with a shared CC0 language model.

No article, authentication tag or error correction is part of this layer.
The low b bits of a channel word carry the canonical code. Higher bits
can be arbitrary. See research/compact197/ for the model and prefix proof.
"""
from __future__ import annotations

from bisect import bisect_right
from functools import lru_cache
from importlib.resources import files
from itertools import accumulate
import json
import re

MAX_BITS = 80
_MAX_BYTES = 96
_MASK = (1 << MAX_BITS) - 1
_TOKEN = re.compile('([А-Яа-яЁё]+|[0-9]+)')


def _cdf(counts):
    return tuple(accumulate(counts, initial=0))


def _reverse(x: int, n: int):
    return int(f'{x:0{n}b}'[::-1], 2)


class _Invalid(Exception):
    pass


class _Interval:
    """An integer half-open subinterval of [0, 2**80)."""

    def __init__(self, value=None):
        self.lo = 0
        self.hi = 1 << MAX_BITS
        self.point = None if value is None else _reverse(value & _MASK, MAX_BITS)

    def locate(self, total):
        return ((self.point - self.lo + 1) * total - 1) // (self.hi - self.lo)

    def refine(self, left, right, total):
        span = self.hi - self.lo
        self.hi = self.lo + span * right // total
        self.lo += span * left // total
        if self.lo == self.hi:
            raise _Invalid

    def symbol(self, cdf, index=0):
        if self.point is not None:
            index = bisect_right(cdf, self.locate(cdf[-1])) - 1
        if not 0 <= index < len(cdf) - 1:
            raise _Invalid
        self.refine(cdf[index], cdf[index + 1], cdf[-1])
        return index

    def uniform(self, total, index=0):
        if self.point is not None:
            index = self.locate(total)
        self.refine(index, index + 1, total)
        return index

    def code(self):
        # The largest fitting dyadic cell has one of two possible sizes.
        shift = (self.hi - self.lo).bit_length() - 1
        while True:
            size = 1 << shift
            first = (self.lo + size - 1) // size
            if (first + 1) * size <= self.hi:
                width = MAX_BITS - shift
                return _reverse(first, width), width
            shift -= 1


# Short lengths have a geometric prior on successive pairs.
_WORDS = _cdf(1 << (7 - i // 2) for i in range(16))
_DIGITS = _cdf(10000 // i for i in range(1, 24))
_START = _cdf([10, 86, 3, 1])
_BARE = _cdf([77, 18, 4, 1])
_LATER = _cdf([95, 4, 1, 1])


def _digits(box, raw):
    n = 1 + box.symbol(_DIGITS, len(raw) - 1)
    value = box.uniform(10 ** n, int(raw) if raw else 0)
    return str(value).zfill(n)


def _case(box, raw, word, prior):
    forms = word, word.capitalize(), word.upper()
    i = box.symbol(prior, forms.index(raw) if raw in forms else 3)
    if i < 3:
        return forms[i]
    mask = box.uniform(1 << len(word), sum(c.isupper() << j for j, c in enumerate(raw)))
    return ''.join(c.upper() if mask >> j & 1 else c for j, c in enumerate(word))


class _Model:
    def __init__(self, data):
        if data['format'] != 2:
            raise ValueError('unsupported compact model')
        self.words = data['words']
        self.ids = {word: i for i, word in enumerate(self.words)}
        self.base = _cdf(data['counts'])
        self.next = {int(i): (r[0], tuple(r[1::2]), _cdf(r[2::2]))
                     for i, r in data['next'].items()}
        self.chars = data['chars']
        self.order = data['order']
        self.alphabet = data['alphabet']
        self.tables = {}
        self.gaps = []
        for j, raw in enumerate(data['punctuation']):
            counts = dict(raw)
            if j >= 2:
                counts[''] = sum(counts.values()) * 2 // 3
            keys = tuple(sorted(counts))
            self.gaps.append((keys, _cdf(counts[k] for k in keys)))

    def punctuation(self, box, kind, raw):
        keys, cdf = self.gaps[kind]
        if box.point is None and raw not in keys:
            raise _Invalid
        return keys[box.symbol(cdf, keys.index(raw) if box.point is None else 0)]

    def word(self, box, prev, index):
        # A sparse conditional CDF mixed with the complete unigram CDF.
        if prev not in self.next:
            return box.symbol(self.base, index)
        escape, ids, local = self.next[prev]

        def cumulative(i):
            return escape * self.base[i] + self.base[-1] * local[bisect_right(ids, i - 1)]

        total = self.base[-1] * (escape + local[-1])
        if box.point is not None:
            target = box.locate(total)
            lo, hi = 0, len(self.words)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if cumulative(mid) <= target:
                    lo = mid
                else:
                    hi = mid
            index = lo
        box.refine(cumulative(index), cumulative(index + 1), total)
        return index

    def letters(self, ctx):
        # Cache only public contexts present in the model.
        while ctx not in self.chars:
            ctx = ctx[1:]
        if ctx not in self.tables:
            raw = self.chars[ctx]
            freqs = [0] * len(self.alphabet)
            for i, count in zip(raw[::2], raw[1::2]):
                freqs[i] = count
            row = _cdf(freqs)
            if ctx:
                prior = self.letters(ctx[1:])
                escape = len(raw) // 2
                row = tuple(a * prior[-1] + b * escape for a, b in zip(row, prior))
            self.tables[ctx] = row
        return self.tables[ctx]

    def spell(self, box, raw):
        ctx = '^'
        word = ''
        for j in range(_MAX_BYTES // 2 + 1):
            cdf = self.letters(ctx)
            index = self.alphabet.index(raw[j]) if j < len(raw) else len(self.alphabet) - 1
            ch = self.alphabet[box.symbol(cdf, index)]
            if ch == '$':
                if not word:
                    raise _Invalid
                return word
            ctx = (ctx + ch)[-self.order:]
            word += ch
        raise _Invalid

    def transfer(self, box, message=''):
        """One decision tree for the encoder and decoder; box.point chooses direction."""
        if box.symbol((0, 31, 32), int(message.isascii() and message.isdigit())):
            return _digits(box, message)
        parts = _TOKEN.split(message) if message else None
        n = box.symbol(_WORDS, len(parts) // 2 - 1 if parts else 0) + 1
        out = self.punctuation(box, 0, parts[0] if parts else '')
        suffix = self.punctuation(box, 1 + min(n, 3), parts[-1] if parts else '')
        prev = -2 if n == 1 else {'?': -3, '!': -4}.get(suffix, -1)
        for j in range(n):
            if j:
                out += self.punctuation(box, 1, parts[2 * j] if parts else '')
            raw = parts[2 * j + 1] if parts else ''
            i = self.word(box, prev, 1 if raw.isdigit() else self.ids.get(raw.lower(), 0))
            if i == 1:
                out += _digits(box, raw)
            else:
                word = self.words[i] if i else self.spell(box, raw.lower())
                out += _case(box, raw, word, _LATER if j else _START if suffix else _BARE)
            prev = i
        return out + suffix


@lru_cache(maxsize=1)
def _model():
    return _Model(json.loads(files(__package__).joinpath('meaning_compact.json').read_bytes()))


def pack(message: str) -> tuple[int, int] | None:
    """Return a low-bit-first canonical code, or None for unsupported strings."""
    if not isinstance(message, str) or not message or len(message) > _MAX_BYTES:
        return None
    try:
        if len(message.encode()) > _MAX_BYTES:
            return None
        box = _Interval()
        if _model().transfer(box, message) != message:
            return None
        return box.code()
    except (_Invalid, UnicodeEncodeError):
        return None


def unpack(value: int) -> str | None:
    """Read one canonical prefix; unrelated high bits are ignored."""
    if type(value) is not int or value < 0:
        return None
    try:
        message = _model().transfer(_Interval(value))
    except _Invalid:
        return None
    encoded = pack(message)
    if encoded is None:
        return None
    code, width = encoded
    return message if (value & ((1 << width) - 1)) == code else None
