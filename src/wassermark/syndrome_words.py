"""Dense word colors for the joint 0-, 8- and 16-bit statistical reader.

Use a single fixed profile. The same syndrome identifies the colors to correct
for either message length, without knowing the source text or its alternatives.
"""
from __future__ import annotations

from functools import lru_cache, reduce
import hashlib
from math import comb
from operator import xor

from .word_payload import Read, WordPayload, _indices, _message, _shared_code
from .wordcode import MIN_WORDS

KEY_BYTES = 38  # 32 bytes for the map and 48 independent bits for the shift
WIDTHS = {
    ("one", .01): (27, 35),
    ("one", .001): (30, 38),
    ("two", .01): (35, 43),
    ("two", .001): (39, 47),
}


class SyndromeWords(WordPayload):
    """S8. A marked text must contain at least 8 + protected edits words.

    One edited word toggles at most two colors. The first 6t bits identify
    the changed colors, and thereby also their effect on the payload bits.
    """

    def __init__(self, key: bytes, *, alpha=.001, protection="one"):
        if not isinstance(key, bytes) or len(key) != KEY_BYTES:
            raise ValueError(f"expected {KEY_BYTES} key bytes")
        if (protection, alpha) not in WIDTHS:
            raise ValueError("use one/two and an alpha of .01 or .001")
        self.short, self.long = WIDTHS[protection, alpha]
        self.alpha, self.protection = alpha, protection
        self.t = self.radius = 2 if protection == "one" else 4
        self.header = 6 * self.t
        self.tag = (1 << self.header) - 1
        self.min_output = MIN_WORDS + self.t // 2
        self._key = key[:32]
        self._offset = int.from_bytes(key[32:], "little") & ((1 << self.long) - 1)
        self.code = _shared_code(63, 1, self.t)
        self.colors = tuple(self._extend(j, check) for j, check in enumerate(self.code.check))
        self._color = lru_cache(maxsize=16384)(self._word)
        base = 257 / 2**self.short + 65536 / 2**self.long
        self._mass = tuple(base * sum(comb(63, k) for k in range(i+1))
                           for i in range(self.t+1))
        if self.false_alarm > alpha:
            raise ArithmeticError("profile exceeds stated false alarm budget")

    def _extend(self, j: int, check: int):
        digest = hashlib.blake2b(bytes([j+1]), key=self._key, digest_size=8,
                                 person=b"S8.tail").digest()
        tail = int.from_bytes(digest, "little") & ((1 << (self.long-self.header))-1)
        return check | (tail << self.header)

    def _word(self, word: str):
        digest = hashlib.blake2b(word.encode(), key=self._key, digest_size=8,
                                 person=b"S8.colors").digest()
        c = digest[0] & 63
        return 0 if c == 0 else self.colors[c-1]

    def center(self, value=None, bits=None):
        bits, index = _message(value, bits)
        long = bits == 16
        width = self.long if long else self.short
        target = ((index << 1) | int(long)) << self.header
        return (target ^ self._offset) & ((1 << width)-1), width

    def read_vector(self, value):
        if type(value) is not int or not 0 <= value < 1 << self.long:
            raise ValueError("bad observation")
        shifted = value ^ self._offset
        support = self.code.repair.get(shifted & self.tag)
        if support is None:
            return Read(False, None, 0, 1., None, "outside")
        corrected = reduce(xor, (self.colors[j] for j in _indices(support)), shifted)
        return self._finish(corrected, support.bit_count())

    def _finish(self, corrected, distance):
        label = corrected >> self.header
        long = label & 1
        if not long:
            label &= (1 << (self.short-self.header))-1
        index = label >> 1
        if index > (65535 if long else 256):
            return Read(False, None, 0, 1., None, "outside")
        p = self._mass[distance]
        if long:
            return Read(True, index, 16, p, distance, "payload")
        if index:
            return Read(True, index-1, 8, p, distance, "payload")
        return Read(True, None, 0, p, distance, "presence")
