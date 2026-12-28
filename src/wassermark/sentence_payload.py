"""Linear word-level writing with whole-sentence repair (S9).

Punctuation is never modulated by the encoder. It delimits sentences.
The protection applies only when their boundaries remain aligned.
"""
from __future__ import annotations

from array import array
from functools import lru_cache, reduce
import hashlib
from math import comb
from operator import xor
import re

from .word_payload import Pair, Prepared, Read
from .syndrome_words import SyndromeWords, KEY_BYTES
from .wordcode import MIN_WORDS, words

WIDTHS = {
    ("one", .01): (26, 34),
    ("one", .001): (29, 37),
    ("two", .01): (35, 43),
    ("two", .001): (38, 46),
}
# Decimal points between digits do not end a sentence.
BOUNDARY = re.compile(r"[!?…]|(?<!\d)\.|\.(?!\d)")


def segments(text):
    """Split only at sentence punctuation, dropping fragments without letters."""
    return tuple(v for piece in BOUNDARY.split(text) if (v := words(piece)))


def _mul(a, b):
    """Product in the 5-bit polynomial basis x^5 + x^2 + 1."""
    y = 0
    while b:
        if b & 1:
            y ^= a
        a <<= 1
        if a & 32:
            a ^= 37
        b >>= 1
    return y


def _check(i, z, t):
    s = 0
    for j in range(2*t):
        s |= z << (5*j)
        z = _mul(i, z)
    return s


@lru_cache(maxsize=2)
def _table(t):
    """Pack up to two (position, nonzero error) pairs in 20 bits, no key."""
    if t not in (1, 2):
        raise ValueError("one or two erroneous positions")
    checks = tuple(tuple(_check(i, z, t) for z in range(32)) for i in range(32))
    repair = array("I", [0]) * (1 << (10*t))
    for i, row in enumerate(checks):
        for z, s in enumerate(row):
            if not z:
                continue
            signature = (i << 5) | z
            if not s or repair[s]:
                raise ArithmeticError("syndrome collision")
            repair[s] = signature
            if t == 2:
                for j in range(i):
                    for y in range(1, 32):
                        u = s ^ checks[j][y]
                        if not u or repair[u]:
                            raise ArithmeticError("syndrome collision")
                        repair[u] = (signature << 10) | (j << 5) | y
    return checks, repair


class SentencePayload(SyndromeWords):
    """Encode by local word choices, restore any one or two sentence symbols."""

    def __init__(self, key: bytes, *, alpha=.001, protection="one"):
        if not isinstance(key, bytes) or len(key) != KEY_BYTES:
            raise ValueError(f"expected {KEY_BYTES} key bytes")
        if (protection, alpha) not in WIDTHS:
            raise ValueError("use one/two and an alpha of .01 or .001")
        self.short, self.long = WIDTHS[protection, alpha]
        self.alpha, self.protection = alpha, protection
        self.t = self.radius = 1 if protection == "one" else 2
        self.header = 10*self.t
        self.tag = (1 << self.header) - 1
        self.min_output = MIN_WORDS + self.t
        self._key = key[:32]
        self._offset = int.from_bytes(key[32:], "little") % (1 << self.long)
        checks, self._repair = _table(self.t)
        self._columns = tuple(self._extend_row(i, row) for i, row in enumerate(checks))
        self._color = lru_cache(maxsize=16384)(self._word)
        base = 257 / 2**self.short + 65536 / 2**self.long
        self._mass = tuple(base * sum(comb(32, k)*31**k for k in range(i+1))
                           for i in range(self.t+1))
        if self.false_alarm > alpha:
            raise ArithmeticError("profile exceeds stated false alarm budget")

    def _extend_row(self, i, row):
        width = self.long-self.header
        tail = [0]*32
        for bit in range(5):
            digest = hashlib.blake2b(bytes([i, bit]), key=self._key, digest_size=8,
                                     person=b"S9.tail").digest()
            b = 1 << bit
            c = int.from_bytes(digest, "little") % (1 << width)
            for x in range(b):
                tail[x+b] = tail[x] ^ c
        return tuple(v | (tail[z] << self.header) for z, v in enumerate(row))

    def _word(self, word: str):
        return hashlib.blake2b(word.encode(), key=self._key, digest_size=8,
                               person=b"S9.symbol").digest()[0] & 31

    def symbol(self, text: str):
        return reduce(xor, map(self._color, words(text)), 0)

    def symbols(self, text: str):
        return tuple(reduce(xor, map(self._color, tokens), 0) for tokens in segments(text))

    def column(self, i: int, z: int):
        if not 0 <= z < 32 or i < 0:
            raise ValueError("invalid sentence position or symbol")
        return self._columns[i % 32][z]

    def observation(self, seq):
        return reduce(xor, (self.column(i,z) for i,z in enumerate(seq)), 0)

    def vector(self, text: str):
        return self.observation(self.symbols(text))

    def error(self, syndrome: int):
        """Return full correction and symbol weight, or None outside the table."""
        if not 0 <= syndrome <= self.tag:
            raise ValueError("invalid syndrome")
        if syndrome == 0:
            return 0, 0
        packed = self._repair[syndrome]
        if not packed:
            return None
        delta = self._columns[(packed >> 5) & 31][packed & 31]
        if packed < 1024:
            return delta, 1
        return delta ^ self._columns[packed >> 15][(packed >> 10) & 31], 2

    def read_vector(self, value):
        if type(value) is not int or not 0 <= value < 1 << self.long:
            raise ValueError("bad observation")
        shifted = value ^ self._offset
        correction = self.error(shifted & self.tag)
        if correction is None:
            return Read(False, None, 0, 1., None, "outside")
        delta, distance = correction
        return self._finish(shifted ^ delta, distance)

    def decode(self, text: str):
        blocks = segments(text)
        if sum(map(len, blocks)) < MIN_WORDS:
            return Read(False, None, 0, 1., None, "short")
        seq = (reduce(xor,map(self._color,b),0) for b in blocks)
        return self.read_vector(self.observation(seq))

    def prepare(self, parts):
        return SentencePrepared(self, parts)


def _end(text):
    """A lattice piece may terminate a sentence, but may not contain two."""
    boundary = BOUNDARY.search(text)
    if boundary and words(text[boundary.end():]):
        raise ValueError("split every sentence into its own row")
    return boundary is not None


class SentencePrepared(Prepared):
    """A row is one sentence. Every choice keeps its sentence boundaries."""

    def __init__(self, reader, parts):
        if isinstance(parts, (str, bytes)):
            raise TypeError("expected a sequence of sentence rows")
        self.reader = reader
        parts = tuple(parts)
        if not parts:
            raise ValueError("no sentences")
        flat, columns = [], []
        self.start = 0
        for i, row in enumerate(parts):
            if isinstance(row, (str, bytes)):
                raise TypeError("a sentence row is a sequence of strings or pairs")
            row = tuple(p if isinstance(p, Pair) else Pair(p,p) for p in row)
            if not any(words(p.first) and words(p.other) for p in row):
                raise ValueError("sentences must remain nonempty")
            for j, p in enumerate(row):
                end = _end(p.first)
                if end != _end(p.other) or (end and j != len(row)-1):
                    raise ValueError("a choice changes a boundary")
                if j == len(row)-1 and i < len(parts)-1 and not end:
                    raise ValueError("missing sentence delimiter")
                a = reader.column(i,reader.symbol(p.first))
                b = reader.column(i,reader.symbol(p.other))
                self.start ^= a
                flat.append(p)
                columns.append(a ^ b)
        self.parts, self.columns = tuple(flat), tuple(columns)
        self._build_bases()


class AlignedSentencePayload(SentencePayload):
    """S9n. Reject unsupported positions and lengths that cannot span D bits."""

    def __init__(self, key: bytes, *, alpha=.001, protection="one"):
        super().__init__(key, alpha=alpha, protection=protection)
        from .word_payload import BinaryBasis
        a = BinaryBasis()
        self.ranks = [0]
        for i in range(32):
            for j in range(5):
                a.add(self.column(i,1 << j), 5*i+j)
            self.ranks.append(a.rank)

    def supports(self, n):
        if type(n) is not int or n < 0:
            raise ValueError("invalid sentence count")
        return self.ranks[min(32,n)] == self.long

    def size(self, n, radius=None):
        if not self.supports(n):
            return 0.
        radius = self.t if radius is None else radius
        if radius not in range(self.t+1):
            raise ValueError("invalid error weight")
        return self._mass[0] * sum(comb(min(32,n),k)*31**k for k in range(radius+1))

    def aligned(self, value, n):
        if not self.supports(n):
            return Read(False, None, 0, 1., None, "rank")
        if type(value) is not int or not 0 <= value < 1 << self.long:
            raise ValueError("bad observation")
        s = (value ^ self._offset) & self.tag
        packed = self._repair[s]
        # For two errors the larger index is always the outer, high field.
        last = packed >> (15 if packed >= 1024 else 5)
        if last >= n:
            return Read(False, None, 0, 1., None, "unobserved")
        answer = self.read_vector(value)
        if not answer.detected:
            return answer
        return Read(True, answer.value, answer.bits, self.size(n, answer.distance),
                    answer.distance, answer.reason)

    def decode(self, text):
        blocks = segments(text)
        if sum(map(len, blocks)) < MIN_WORDS:
            return Read(False, None, 0, 1., None, "short")
        if not self.supports(len(blocks)):
            return Read(False, None, 0, 1., None, "rank")
        seq = (reduce(xor,map(self._color,b),0) for b in blocks)
        return self.aligned(self.observation(seq),len(blocks))

    def prepare(self, parts):
        return AlignedPrepared(self, parts)


class AlignedPrepared(SentencePrepared):
    def __init__(self, reader, parts):
        parts = tuple(parts)
        super().__init__(reader, parts)
        self.supported = reader.supports(len(parts))

    def solve(self, value=None, *, bits=None):
        if not self.supported:
            self.reader.center(value, bits)  # still reject invalid payloads
            return None
        return super().solve(value, bits=bits)
