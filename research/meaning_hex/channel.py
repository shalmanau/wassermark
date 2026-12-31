"""S143. Public fixed-width number, a single additional profile alongside S134."""

from functools import reduce
from operator import xor
import re

import bchlib

from wassermark.meaning_bag import Bag, Reading, read, reconcile
from wassermark.meaning_editor import upper_bound
from wassermark.meaning_provider import MAX_CHARS, _intact
from wassermark.meaning_select import Choice
from wassermark.meaning_sparse import Found
from wassermark.meaning_style import guarded
from wassermark.meaning_text import SEED, apply, words
from wassermark.word_payload import BinaryBasis

TAG = 15
HEX = re.compile("[0-9a-f]{16}")


def span(vectors):
    basis = BinaryBasis()
    for i, vector in enumerate(vectors):
        basis.add(vector, i)
    return basis


class Hex(Bag):
    """Reuse the S134 text mapping and selector, changing the width and frame."""

    def __init__(self, length):
        self.length = length
        m = {127: 7, 248: 8}[length]
        self.bch = bchlib.BCH(t=2, m=m)
        self.check = self.bch.ecc_bits
        self.k = (length - self.check) // 8
        self.pad = 8 * self.bch.ecc_bytes - self.check
        self.payload_start = self.check + TAG
        self.width = self.payload_start + 64
        self.mask = (1 << length) - 1
        self.salt = SEED + b"/fixed-hex64/v1/" + bytes([m])
        self.origin = self.hash(b"#") & self.mask
        self.system = [self.col(i) for i in range(length)]
        if span(self.system).rank != self.width:
            raise ArithmeticError("projection does not span all requested bits")

    def _parts(self, x):
        data = bytearray((x & ((1 << (8 * self.k)) - 1)).to_bytes(self.k, "little"))
        bits = (x >> (8 * self.k)) & ((1 << self.check) - 1)
        ecc = bytearray((bits << self.pad).to_bytes(self.bch.ecc_bytes, "big"))
        return data, ecc

    def col(self, i):
        # m=7 exposes 112 data bits in the byte API. Extend the shortened
        # 126-bit code by its all-ones coset to use the 127th coordinate.
        x = 1 << i
        if self.length == 127 and i == 126:
            x ^= self.mask
        data, ecc = self._parts(x)
        syndrome = (int.from_bytes(self.bch.encode(data), "big") ^ int.from_bytes(ecc, "big")) >> self.pad
        dense = self.hash(b"p" + bytes([i])) & ((1 << (TAG + 64)) - 1)
        return syndrome | (dense << self.check)

    def bits(self, seq):
        odd = set()
        for token in seq:
            odd.symmetric_difference_update((token,))
        return reduce(xor, (1 << (self.hash(b"w" + s.encode()) % self.length) for s in odd), 0)

    def correct(self, x):
        if not 0 <= x <= self.mask:
            raise ValueError("state outside profile")
        # At most one coset can be within distance two. The extra coordinate
        # counts towards the same two-error budget as the shortened word.
        for high in ((0, 1) if self.length == 127 else (0,)):
            complement = self.mask if high else 0
            shifted = x ^ complement
            data, ecc = self._parts(shifted)
            count = self.bch.decode(data, recv_ecc=ecc)
            extra = shifted >> (8 * self.k + self.check)
            if count < 0 or count + extra > 2:
                continue
            self.bch.correct(data, ecc)
            if self.bch.encode(data) != ecc:
                continue
            fixed = int.from_bytes(data, "little")
            fixed |= (int.from_bytes(ecc, "big") >> self.pad) << (8 * self.k)
            fixed ^= complement
            if (fixed ^ x).bit_count() == count + extra:
                return fixed, count + extra
        return None

    def raw(self, x):
        result = self.correct(x)
        if result is None:
            return None
        fixed, count = result
        value = self.project(fixed)
        if value & ((1 << self.payload_start) - 1):
            return None
        return Reading(f"{value >> self.payload_start:016x}", count)

    def options(self, source, edits):
        choices, variants = [], []
        for edit in edits:
            change = self.bits(words(source[edit.start:edit.end])) ^ self.bits(words(edit.text))
            delta = self.project(change)
            if delta:
                choices.append(Choice(edit.start, edit.end, delta, edit.cost))
                variants.append(edit)
        return choices, variants

    def problem(self, source, edits, mail):
        if not isinstance(mail, str) or not HEX.fullmatch(mail):
            raise ValueError("expected exactly 16 lowercase hexadecimal digits")
        before = self.project(self.origin ^ self.bits(words(source)))
        target = before ^ (int(mail, 16) << self.payload_start)
        return self.width, target, *self.options(source, edits)

    def combined(self, text):
        result = self.read(text)
        if result is None:
            return read(text)
        return reconcile(read(text), [Found(result.message, "H1", bool(result.flips))])

    def guarded_write(self, bank, mail):
        return checked_write(self, bank, mail, self.width)


def checked_write(codec, bank, mail, width):
    """Apply the S140 resource and style checks, including independent final reading."""
    if not isinstance(mail, str) or not HEX.fullmatch(mail):
        raise ValueError("expected exactly 16 lowercase hexadecimal digits")
    source = bank.source
    if upper_bound(bank.edits) < width:
        return None
    packet = guarded(source, bank.edits, lambda edits: codec.write(source, edits, mail)[1])
    if not packet:
        return None
    result = codec.combined(packet.text)
    if (not isinstance(result, Found) or result.message != mail or result.corrected
            or result.tentative or result.method not in ("H1", "A", "E1", "E2", "E3")
            or not packet.edits or len(packet.text) > MAX_CHARS
            or any(e not in bank.edits for e in packet.edits)
            or apply(source, packet.edits) != packet.text or words(source) == words(packet.text)
            or not _intact(source, packet.text)):
        return None
    return packet
