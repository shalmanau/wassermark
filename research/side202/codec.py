"""Experimental, article-conditioned source code. The channel is separate.

A public bucket selects a string only if it is unique in the received
article. Neither the source article nor its dictionary is sent. Low binary
digits come first. Class and lane widths do not depend on the dictionary.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2s
import re

from wassermark import meaning_message
from wassermark.meaning_text import valid_message

BITS = (8, 10, 11, 14)
SEPARATORS = (" ", ", ", " / ", " — ")
TOKEN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*|\d+")
NUMBER, CAPITAL, WORD, EXCERPT = range(4)


def vocabulary(text):
    """Literal code points, including case, leading digits, and internal gaps."""
    tables = [set() for _ in BITS]
    tokens = list(TOKEN.finditer(text))
    for j, t in enumerate(tokens):
        word = t.group()
        if valid_message(word):
            tables[NUMBER if word.isdecimal() else WORD].add(word)
        upper = word[0].isupper()
        for i in range(j, max(-1, j - 5), -1):
            start = tokens[i]
            phrase = text[start.start():t.end()]
            if len(phrase) > 96 or not valid_message(phrase):
                break
            if i < j:
                tables[EXCERPT].add(phrase)
                upper = (
                    upper and start.group()[0].isupper()
                    and text[start.end():tokens[i + 1].start()] == " "
                )
            if upper and j - i < 3:
                tables[CAPITAL].add(phrase)
    return tuple(frozenset(v) for v in tables)


def labels(text):
    # A stable public partition, not a secret or a claim of confidentiality.
    return int.from_bytes(
        blake2s(text.encode(), digest_size=8, person=b"side202").digest(), "little"
    )


def address(label, lane, bits):
    return (label >> (16 * lane)) % (1 << bits)


@dataclass(frozen=True)
class Packet:
    value: int
    width: int
    # Training/evaluation metadata, never used to decode.
    refs: tuple[tuple[int, str], ...] = ()


def append(left, right):
    return Packet(
        left.value | (right.value << left.width),
        left.width + right.width,
        left.refs + right.refs,
    )


class Book:
    """One local article. rank=True selects a deliberately fragile comparator."""

    def __init__(self, text):
        self.items = vocabulary(text)
        self._lanes = {}
        self._ordered = {}

    def table(self, kind, lane):
        key = (kind, lane)
        if key not in self._lanes:
            groups = {}
            for word in self.items[kind]:
                i = address(labels(word), lane, BITS[kind])
                groups[i] = None if i in groups else word
            self._lanes[key] = groups
        return self._lanes[key]

    def ordered(self, kind):
        if kind not in self._ordered:
            self._ordered[kind] = sorted(self.items[kind])
        return self._ordered[kind]

    def atom(self, word, *, rank=False):
        for kind, bits in enumerate(BITS):
            if word not in self.items[kind]:
                continue
            if rank:
                index = self.ordered(kind).index(word)
                if index < 1 << bits:
                    return Packet(kind | (index << 2), bits + 2, ((kind, word),))
                continue
            label = labels(word)
            for lane in range(4):
                slot = address(label, lane, bits)
                if self.table(kind, lane).get(slot) == word:
                    value = kind | (lane << 2) | (slot << 4)
                    return Packet(value, bits + 4, ((kind, word),))

    def resolve(self, value, *, rank=False):
        kind = value & 3
        bits = BITS[kind]
        if rank:
            width = bits + 2
            slot = (value >> 2) % (1 << bits)
            rows = self.ordered(kind)
            return (rows[slot] if slot < len(rows) else None), width
        lane = (value >> 2) & 3
        slot = (value >> 4) % (1 << bits)
        return self.table(kind, lane).get(slot), bits + 4

    def pointer(self, message, *, rank=False):
        """One of two fixed grammars. Exact matching, no generated completions."""
        if not isinstance(message, str) or not valid_message(message):
            return
        if atom := self.atom(message, rank=rank):
            # Even the longest single reference is shorter than any pair.
            return append(Packet(1, 2), atom)
        forms = []
        for sep, delim in enumerate(SEPARATORS):
            start = 0
            while (i := message.find(delim, start)) != -1:
                start = i + 1
                first = self.atom(message[:i], rank=rank)
                if not first:
                    continue
                last = self.atom(message[i + len(delim):], rank=rank)
                if last:
                    head = Packet(3 | (sep << 2), 4)
                    forms.append(append(append(head, first), last))
        return min(forms, key=lambda x: x.width, default=None)

    def pack(self, message, *, rank=False):
        pointer = self.pointer(message, rank=rank)
        plain = meaning_message.pack(message)
        if plain and plain[1] + 1 <= meaning_message.MAX_BITS:
            other = Packet(plain[0] << 1, plain[1] + 1)
            if pointer is None or other.width <= pointer.width:
                return other
        return pointer

    def unpack(self, value, *, rank=False):
        if type(value) is not int or value < 0:
            return
        if not value & 1:
            raw = value >> 1
            text = meaning_message.unpack(raw)
            if text and meaning_message.pack(text)[1] < meaning_message.MAX_BITS:
                return text
            return
        if value & 3 == 1:
            return self.resolve(value >> 2, rank=rank)[0]
        joiner = SEPARATORS[(value >> 2) & 3]
        first, width = self.resolve(value >> 4, rank=rank)
        if first:
            second, _ = self.resolve(value >> (4 + width), rank=rank)
            if second:
                message = first + joiner + second
                if valid_message(message):
                    return message

    def retains(self, packet):
        return all(word in self.items[kind] for kind, word in packet.refs)


def pack(text: str, message: str) -> tuple[int, int] | None:
    packet = Book(text).pack(message)
    if packet:
        return packet.value, packet.width


def unpack(text: str, value: int) -> str | None:
    return Book(text).unpack(value)
