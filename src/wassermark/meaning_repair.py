"""Experimental S95 reader and writer for partial typo recovery.

One agreed projection is part of the protocol. Never try all projections at
read time. Only the supplied edits can reach the output text. The reader's
spelling hypotheses are transient and affect message extraction alone.
See research/meaning_repair for assumptions and the combined S88+S95 bound.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import shake_128

from .meaning_frame import deserialize, serialize
from .meaning_text import (
    CHECK, MASK, SEED, WIDTH, Edit, _Profile, _decode, _digest, _options,
    _pieces, apply, check_width, valid_message,
)

LEVELS = (0, 1, 3, 7)
_LIMIT = LEVELS[-1]


@dataclass(frozen=True)
class Decoded:
    message: str
    channel: str
    corrected: bool = False
    rank: int = 0


@dataclass(frozen=True)
class Encoded:
    text: str
    edits: tuple[Edit, ...]
    width: int
    level: int


def guards(n: int) -> tuple[int, int, int, int]:
    """Total check bits for reading directly, or through ranks 1, 3 and 7."""
    if n < 1:
        raise ValueError("expected at least one group")
    spare = (Fraction(1, 1000) - Fraction(1, 1 << CHECK)
             - Fraction(1 + MASK*n, 1 << check_width(n, True)))

    def bits(p):
        return ((p.denominator - 1) // p.numerator).bit_length()

    direct = bits(spare)
    first = bits((spare - Fraction(1, 1 << direct)) / 2)
    return direct, first, first + 2, first + 3


def _deletions(word):
    for j in range(len(word)):
        yield j, word[:j] + word[j+1:]


def _hypotheses(p):
    """Rank one-token repairs using evidence internal to this received text."""
    tokens = p.tokens
    counts = Counter(tokens)
    words = {w for w in counts if 3 <= len(w) <= 25 and w.isalpha()}
    # A missing character, or a mismatch at the same position. Bound very
    # large buckets even for inputs made of deliberately similar words.
    longer, peers = defaultdict(list), defaultdict(list)
    for w in sorted(words, key=lambda x: (-counts[x], x)):
        for j, short in _deletions(w):
            for bucket in (longer[short], peers[j, short]):
                if len(bucket) <= _LIMIT and (not bucket or bucket[-1] != w):
                    bucket.append(w)

    pairs, centers = Counter(), defaultdict(Counter)
    for i, w in enumerate(tokens):
        if i and p.groups[i-1] == p.groups[i]:
            pairs[tokens[i-1], w] += 1
            if i+1 < len(tokens) and p.groups[i+1] == p.groups[i]:
                centers[tokens[i-1], tokens[i+1]][w] += 1
    common = {k: v.most_common(_LIMIT+1) for k, v in centers.items()}
    ranked = {}

    def add(a, b, new, support, spelling, context):
        change = (a, b, new)
        length = len(new or tokens[a])
        score = (int(spelling) + int(context), spelling, support > 1, length, support)
        if change not in ranked or ranked[change] < score:
            ranked[change] = score

    for i, old in enumerate(tokens):
        left = tokens[i-1] if i and p.groups[i-1] == p.groups[i] else ""
        right = (tokens[i+1] if i+1 < len(tokens) and p.groups[i+1] == p.groups[i]
                 else "")
        if counts[old] == 1 and old in words and 4 <= len(old) <= 24:
            near = set(longer.get(old, ()))
            for j, short in _deletions(old):
                near.update(peers.get((j, short), ()))
                if short in words:
                    near.add(short)
            for new in near - {old}:
                known = (left, new) in pairs or (new, right) in pairs
                add(i, i+1, new, counts[new], True, known)
        if left and right:
            for new, freq in common.get((left, right), ()):
                if new != old:
                    add(i, i+1, new, freq, False, True)
            if (left, right) in pairs:
                add(i, i+1, "", pairs[left, right], False, True)
        if right:
            for new, freq in common.get((old, right), ()):
                add(i+1, i+1, new, freq, False, True)

    return sorted(ranked, key=lambda x: (tuple(-z for z in ranked[x]), x))


class _Sketch(_Profile):
    """One local transition chain per sentence, without S88's symbol limit."""

    def __init__(self, p, key=SEED, kind="min2"):
        if kind not in ("min1", "min2", "set", "raw"):
            raise ValueError("unknown projection")
        super().__init__(p, True, key + b"/s95/" + kind.encode())
        self.kind = kind
        self.guards = guards(p.n)
        self.check = self.guards[0]
        self._orders = ({}, {})
        self._signatures = {"": ""}

    def signature(self, word):
        if self.kind == "raw":
            return word
        if word not in self._signatures:
            chars = sorted(set(word))
            if self.kind == "set":
                feature = "".join(chars)
            else:
                first, second = self._orders
                for c in chars:
                    if c not in first:
                        order = shake_128(self.key + b"\0rank:" + c.encode()).digest(16)
                        first[c], second[c] = order[:8], order[8:]
                feature = min(chars, key=first.__getitem__)
                if self.kind == "min2":
                    feature += min(chars, key=second.__getitem__)
            self._signatures[word] = feature
        return self._signatures[word]

    def _links(self, left, seq, right):
        x = 0
        a = self.signature(left)
        for word in (*seq, right):
            b = self.signature(word)
            if a != b:
                x ^= _digest(self.key, b"link:" + a.encode() + b"\0" + b.encode())
            a = b
        return x

    def _symbol(self, i, v):
        return v

    def corrections(self):
        """Nonzero differences, ranked before observing the shift or checks."""
        p = self.p
        seen = set()
        for a, b, word in _hypotheses(p):
            left = p.tokens[a-1] if a and p.groups[a-1] == p.groups[a] else ""
            right = p.tokens[b] if b < len(p.tokens) and p.groups[a] == p.groups[b] else ""
            delta = (self._links(left, p.tokens[a:b], right)
                     ^ self._links(left, (word,) if word else (), right))
            if delta and delta not in seen:
                yield delta
                seen.add(delta)
                if len(seen) == _LIMIT:
                    return

    def _message(self, value, rank):
        if value & ((1 << self.check) - 1):
            return None
        frame = value >> self.check
        message = deserialize(frame, WIDTH - self.check)
        if not message or not valid_message(message):
            return None
        if rank:
            bits = self.guards[rank.bit_length()]
            _, size = serialize(message)
            if bits + size > WIDTH or (frame >> size) & ((1 << (bits-self.check)) - 1):
                return None
        return Decoded(message, "sketch", bool(rank), rank)

    def read(self):
        value = self.value()
        direct = self._message(value, 0)
        if direct:
            return direct
        found = None
        for rank, delta in enumerate(self.corrections(), 1):
            hit = self._message(value ^ delta, rank)
            if hit:
                if found and found.message != hit.message:
                    return None
                found = found or hit
        return found


def decode(text: str, *, key: bytes = SEED, kind: str = "min2") -> Decoded | None:
    """Preserve S88 precedence, then try one S95 projection and its list."""
    p = _pieces(text)
    if not p.n:
        return None
    prior = _decode(p, key)
    if prior:
        return Decoded(prior.message, "sentence" if prior.protected else "exact", prior.corrected)
    return _Sketch(p, key, kind).read()


def encode(text: str, message: str, edits, *, key: bytes = SEED, kind: str = "min2",
           level: int = 0) -> Encoded | None:
    """Try one C record. Level buys checking space for the top 0, 1, 3 or 7 repairs."""
    from .meaning_select import capacity, select
    if level not in LEVELS:
        raise ValueError("expected level 0, 1, 3 or 7")
    if not valid_message(message):
        return None
    p = _pieces(text)
    if not p.n:
        return None
    profile = _Sketch(p, key, kind)
    value, size = serialize(message)
    width = size + profile.guards[LEVELS.index(level)]
    if width > WIDTH:
        return None
    options, variants = _options(p, profile, edits, width)
    if capacity(options) + 5.0 < width:
        return None
    target = ((value << profile.check) ^ profile.value()) & ((1 << width) - 1)
    indices = select(options, target, width)
    if indices is None:
        return None
    chosen = tuple(sorted((variants[i] for i in indices), key=lambda e: e.start))
    result = apply(text, chosen)
    if decode(result, key=key, kind=kind) == Decoded(message, "sketch"):
        return Encoded(result, chosen, width, level)
    return None
