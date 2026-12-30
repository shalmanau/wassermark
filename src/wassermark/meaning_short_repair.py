"""Experimental lower-rate symbols for one-group recovery (S104).

One schedule is part of the selected protocol. Never try several schedules
at read time. The ordinary compact B is the only allowed fallback. The
protected channel shares S88 boundaries, offset, framing and edit intervals.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
from functools import lru_cache

from . import meaning_text as core
from .meaning_frame import _EN, _RU
from .meaning_select import capacity, select

# The exact measure of the S92 prefixes of one letter, or a lowercase pair
# in one alphabet. Derivation and proof in research/meaning_short_repair/.
_DEN = 1 << 14
_EXTRA = 59*64 + 59*32 + 26**2 + 33**2
_LETTERS = frozenset(_EN + _RU + _EN.upper() + _RU.upper())
_SPARSE = ("long4", "short4", "lengths", "binary", "poly1", "lexical", "order4", "orderfit")
DEFAULT = "reserve"


def _eligible(text):
    return ((len(text) == 1 and text in _LETTERS)
            or (len(text) == 2 and any(text[0] in a and text[1] in a for a in (_EN, _RU))))


@dataclass(frozen=True)
class Schedule:
    """A fixed, text-independent allocation for n groups."""
    n: int
    base: int
    extras: int
    check: int
    reserve: bool = False
    feature: str = "links"
    hamming: bool = False

    def width(self, i):
        if not 0 <= i < self.n:
            raise IndexError("no such group")
        return self.base + (i+1)*self.extras//self.n - i*self.extras//self.n

    @property
    def maximum(self):
        return self.base + int(bool(self.extras))

    @property
    def bits(self):
        return self.n*self.base + self.extras

    @property
    def volume(self):
        return 1 + self.n*((1 << self.base)-1) + self.extras*(1 << self.base)

    @property
    def labels(self):
        return (self.n.bit_length() if self.hamming else
                2*self.maximum-1 + (self.n-1).bit_length())

    def free(self, text):
        return self.reserve and _eligible(text)


@lru_cache(maxsize=256)
def _ranks(n):
    """Integer expectations times a common denominator for all six widths."""
    draws = core.CHECK + (15*n).bit_length() + 10
    den = n << 6
    ranks = [0]
    for width in range(1, 7):
        counts = [1] + [0]*width
        for _ in range(draws):
            for r in range(width, -1, -1):
                advance = counts[r] * (64 - (1 << (6-width+r)))
                counts[r] = counts[r]*den - advance
                if r < width:
                    counts[r+1] += advance
        ranks.append(sum(i*y for i, y in enumerate(counts)))
    return tuple(ranks), den**draws


def _fill(n, check, reserve):
    budget = (1 << (check-core.CHECK)) * _DEN // (_DEN + reserve*_EXTRA)
    base = min(6, (1 + (budget-1)//n).bit_length()-1)
    if base < 2:
        return None
    extras = 0 if base == 6 else (budget-1-n*((1 << base)-1)) >> base
    return Schedule(n, base, extras, check, reserve)


def _optimal(n, reserve):
    ranks, den = _ranks(n)
    candidates = []
    for h in range((3*n).bit_length(), (63*n).bit_length()+2):
        spec = _fill(n, core.CHECK+h, reserve)
        if spec is not None:
            expected = (n-spec.extras)*ranks[spec.base] + spec.extras*ranks[spec.maximum]
            score = expected - (spec.check-int(reserve))*den
            candidates.append((score, -spec.check, spec))
    return max(candidates)[2]


@lru_cache(maxsize=512)
def schedule(n: int, scheme: str = DEFAULT) -> Schedule:
    """Return one protocol choice. No key, text, message or writer is consulted."""
    if type(n) is not int or not 1 <= n < (1 << 32):
        raise ValueError("expected 1 to 2^32-1 groups")
    if scheme in _SPARSE and n >= 64:
        h = n.bit_length()
        reserve = (n+1)*(_DEN+_EXTRA) <= (_DEN << h)
        feature = {"poly1": "long4", "binary": "links"}.get(scheme, scheme)
        spec = Schedule(n, 1, 0, core.CHECK+h, reserve, feature, scheme != "poly1")
    elif scheme in ("mix", "reserve", *_SPARSE):
        spec = _optimal(n, scheme != "mix")
    elif scheme in ("q2", "q3", "q4", "q5", "q6", "mix2", "mix3", "mix4", "mix5"):
        k = int(scheme[-1])
        check = core.CHECK + (n*((1 << k)-1)).bit_length()
        spec = (_fill(n, check, False) if scheme.startswith("mix")
                else Schedule(n, k, 0, check))
    else:
        raise ValueError("unknown protection schedule")
    assert spec.labels <= spec.check - int(spec.reserve)
    assert spec.volume*(_DEN + spec.reserve*_EXTRA) <= (_DEN << (spec.check-core.CHECK))
    return spec


def _rotate(v, shift, width):
    shift %= width
    return ((v << shift) | (v >> (width-shift))) & ((1 << width)-1)


class _Profile(core._Profile):
    def __init__(self, p, key=core.SEED, scheme=DEFAULT, *, vocabulary=None):
        super().__init__(p, True, key)
        self.spec = schedule(p.n, scheme)
        self.check = self.spec.check
        self.label_bits = self.spec.labels
        self.vocabulary = vocabulary
        if self.spec.feature == "lexical" and vocabulary is None:
            raise ValueError("the lexical ablation requires a frozen vocabulary")

    def _links(self, left, seq, right):
        mode = self.spec.feature
        if mode == "links":
            return super()._links(left, seq, right)
        if mode in ("long4", "order4"):
            first = sum(len(x) >= 4 for x in seq)
        elif mode in ("lengths", "orderfit"):
            # Ten length classes fitted on the S113b training differences.
            first = sum(len(x) not in (4, 6) for x in seq)
        elif mode == "short4":
            first = sum(len(x) < 4 for x in seq)
        elif mode == "lexical":
            first = sum(x in self.vocabulary for x in seq)
        else:
            raise ValueError("unknown projection")
        if mode in ("order4", "orderfit"):
            first += sum(len(x) >= 7 for x in seq[1::2])
        return first & 1

    def delta(self, edit):
        result = super().delta(edit)
        if result is None or self.spec.maximum != 1:
            return result
        a, _, delta = result
        p = self.p
        i = p.groups[a]
        first = bisect_left(p.groups, i)
        last = bisect_left(p.groups, i+1, first)
        if self.spec.feature in ("order4", "orderfit"):
            b = bisect_left(p.ends, edit.end)+1
            before = p.tokens[first:last]
            after = p.tokens[first:a] + core.words(edit.text) + p.tokens[b:last]
            changed = self._links("", before, "") ^ self._links("", after, "")
            delta = self._symbol(i, changed)
        # All flips have exactly the same contribution at this position.
        # Taking at most one also permits nonlinear whole-group features.
        return first, last, delta

    def _symbol(self, i, v):
        k = self.spec.width(i)
        v &= (1 << k)-1
        if not v:
            return 0
        if self.spec.hamming:
            label = i+1
        else:
            width = self.spec.maximum
            u = _rotate(v, i, width) if k < width else v
            label = u | (core._polynomial_product(i, u) << width)
        if i not in self.columns:
            prefix = b"column:"+i.to_bytes(4, "little")
            self.columns[i] = tuple(core._digest(self.key, prefix+bytes([j])) >> self.label_bits
                                    for j in range(k))
        high = 0
        for j, column in enumerate(self.columns[i]):
            if v & (1 << j):
                high ^= column
        return (high << self.label_bits) | label

    def _repair(self, value):
        label = value & ((1 << self.label_bits)-1)
        if not label:
            return value, False
        if self.spec.hamming:
            if label > self.n:
                return None, False
            return value ^ self._symbol(label-1, 1), True
        width = self.spec.maximum
        u = label & ((1 << width)-1)
        i = core._quotient(label >> width, u)
        if i is None or i >= self.n:
            return None, False
        k = self.spec.width(i)
        v = _rotate(u, -i, width) if k < width else u
        if v >= (1 << k):
            return None, False
        return value ^ self._symbol(i, v), True

    def read(self):
        if self.spec.bits < self.check+5:
            return None
        value, corrected = self._repair(self.value())
        if value is None or value & ((1 << (self.check-self.spec.reserve))-1):
            return None
        text = core.deserialize(value >> self.check, core.WIDTH-self.check)
        if not text or not core.valid_message(text):
            return None
        free = self.spec.free(text)
        if (value & ((1 << (self.check-free))-1)
                or self.check + core.serialize(text)[1] - free > self.spec.bits):
            return None
        return core.Decoded(text, True, corrected)


def _decode(p, key, scheme, vocabulary):
    if not p.n:
        return None
    return (_Profile(p, key, scheme, vocabulary=vocabulary).read()
            or core._Profile(p, False, key).read())


def decode(text: str, *, key=core.SEED, scheme=DEFAULT, vocabulary=None) -> core.Decoded | None:
    """Use exactly one A schedule and the unchanged compact B fallback."""
    return _decode(core._pieces(text), key, scheme, vocabulary)


def _drop(v, bit):
    return (v & ((1 << bit)-1)) | ((v >> (bit+1)) << bit)


def _problem(profile, edits, message):
    frame, count = core.serialize(message)
    check = profile.check
    width = count+check
    free = profile.protected and profile.spec.free(message)
    if width > core.WIDTH or (profile.protected and width-free > profile.spec.bits):
        return None
    choices, variants = core._options(profile.p, profile, edits, width)
    target = ((frame << check) ^ profile.value()) & ((1 << width)-1)
    if free:
        choices = [replace(e, delta=_drop(e.delta, check-1)) for e in choices]
        target = _drop(target, check-1)
        width -= 1
    return choices, variants, target, width


def encode(text: str, message: str, edits, *, key=core.SEED, scheme=DEFAULT,
           protect: bool | None = None, vocabulary=None) -> core.Encoded | None:
    """Width is the number of constrained bits, excluding any free check bit."""
    p = core._pieces(text)
    if not p.n or not core.valid_message(message):
        return None
    edits = tuple(edits)
    for safe in ((True, False) if protect is None else (protect,)):
        profile = (_Profile(p, key, scheme, vocabulary=vocabulary)
                   if safe else core._Profile(p, False, key))
        problem = _problem(profile, edits, message)
        if problem is None:
            continue
        choices, variants, target, width = problem
        if capacity(choices)+5 < width:
            continue
        indices = select(choices, target, width)
        if indices is None:
            continue
        chosen = tuple(sorted((variants[i] for i in indices), key=lambda x: x.start))
        result = core.apply(text, chosen)
        if decode(result, key=key, scheme=scheme, vocabulary=vocabulary) == core.Decoded(message, safe):
            return core.Encoded(result, chosen, safe, width)
    return None
