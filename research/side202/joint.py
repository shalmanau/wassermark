"""One public bucket for a pair of literal references, research protocol B."""

from __future__ import annotations

from hashlib import blake2s
from itertools import product

from wassermark import meaning_message
from wassermark.meaning_text import valid_message

from .codec import BITS, SEPARATORS, Book, Packet, address, append, labels

BASE_BITS = (5, 7, 9, 12)
LANE = ((0, 1), (1, 2), (3, 3), (7, 3))
SIDES = (b"Lside202", b"Rside202")


def independent_model(m, n, cells):
    """Probability that a fixed pair is alone, under fully random tables.

    Keep the mass of drawing k distinct nonzero left differences after each
    draw. Then every right difference must avoid zero and these k labels.
    Purely a model of the phrase source, not a guarantee for fixed tables.
    """
    if min(m, n, cells) < 1:
        raise ValueError("positive set sizes required")
    if n < m:
        m, n = n, m
    mass = [1.0]
    for _ in range(m - 1):
        nxt = [0.0] * (len(mass) + 1)
        for k, amount in enumerate(mass):
            nxt[k] += amount * k / cells
            nxt[k + 1] += amount * max(cells - k - 1, 0) / cells
        mass = nxt
    return sum(
        amount * (max(cells - k - 1, 0) / cells) ** (n - 1)
        for k, amount in enumerate(mass)
    )


def unique_pair(first, second, slot):
    """Map two dictionaries of slot->word/None to the only matching pair."""
    result = None
    for where, left in first.items():
        other = where ^ slot
        if other in second:
            right = second[other]
            if result is not None or left is None or right is None:
                return
            result = left, right
    return result


def fields(value):
    sep = (value >> 2) & 3
    a = (value >> 4) & 3
    b = (value >> 6) & 3
    for lane, (code, size) in enumerate(LANE):
        if (value >> 8) % (1 << size) == code:
            bits = BASE_BITS[a] + BASE_BITS[b] + 4 * (lane == 3)
            slot = (value >> (8 + size)) % (1 << bits)
            return sep, a, b, lane, bits, slot


class Joint:
    """Lazy dictionaries, bounded by the vocabulary of this one article."""

    def __init__(self, book: Book):
        self.book = book
        self._tags = {}
        self._owners = {}

    def label(self, word, side):
        key = (word, side)
        if key not in self._tags:
            digest = blake2s(word.encode(), person=SIDES[side], digest_size=16).digest()
            self._tags[key] = int.from_bytes(digest, "little")
        return self._tags[key]

    def cell(self, word, side, lane, bits):
        return (self.label(word, side) >> (32 * lane)) % (1 << bits)

    def owners(self, kind, side, lane, bits):
        key = (kind, side, lane, bits)
        if key not in self._owners:
            table = {}
            for word in self.book.items[kind]:
                where = self.cell(word, side, lane, bits)
                table[where] = None if where in table else word
            self._owners[key] = table
        return self._owners[key]

    def resolve(self, a, b, lane, bits, slot):
        left = self.owners(a, 0, lane, bits)
        right = self.owners(b, 1, lane, bits)
        return unique_pair(left, right, slot)

    def pair_codes(self, a, x, b, y, sep):
        if (x not in self.book.items[a] or y not in self.book.items[b]
                or not valid_message(x + SEPARATORS[sep] + y)):
            return
        header = 3 | (sep << 2) | (a << 4) | (b << 6)
        for lane, (code, size) in enumerate(LANE):
            bits = BASE_BITS[a] + BASE_BITS[b] + 4 * (lane == 3)
            slot = self.cell(x, 0, lane, bits) ^ self.cell(y, 1, lane, bits)
            if self.resolve(a, b, lane, bits, slot) == (x, y):
                value = header | (code << 8) | (slot << (8 + size))
                yield Packet(value, 8 + size + bits, ((a, x), (b, y)))

    def kind(self, word):
        for kind, members in enumerate(self.book.items):
            if word in members:
                return kind

    def options(self, message):
        """One spelling, up to four lanes of its cheapest representation."""
        if not isinstance(message, str) or not valid_message(message):
            return []
        forms = []
        if (plain := meaning_message.pack(message)) and plain[1] < meaning_message.MAX_BITS:
            forms.append([Packet(plain[0] << 1, plain[1] + 1)])
        if atom := self.book.atom(message):
            forms.append([append(Packet(1, 2), atom)])
        for k, sep in enumerate(SEPARATORS):
            start = 0
            while (i := message.find(sep, start)) >= 0:
                start = i + 1
                x, y = message[:i], message[i + len(sep):]
                a, b = self.kind(x), self.kind(y)
                if a is not None and b is not None:
                    if choices := list(self.pair_codes(a, x, b, y, k)):
                        forms.append(choices)
        return min(forms, key=lambda group: group[0].width, default=[])

    def unpack(self, value):
        if type(value) is not int or value < 0:
            return
        if value & 3 != 3:
            return self.book.unpack(value)
        sep, a, b, lane, bits, slot = fields(value)
        pair = self.resolve(a, b, lane, bits, slot)
        if pair:
            message = SEPARATORS[sep].join(pair)
            if valid_message(message):
                return message


def original_options(book, message):
    """Additional valid lanes for the separately addressed S202-A baseline."""
    primary = book.pack(message)
    if not primary:
        return []
    if len(primary.refs) != 2:
        return [primary]
    atoms = []
    for kind, word in primary.refs:
        choices = []
        for lane in range(4):
            width = BITS[kind]
            slot = address(labels(word), lane, width)
            if book.table(kind, lane).get(slot) == word:
                code = kind | (lane << 2) | (slot << 4)
                choices.append(Packet(code, width + 4, ((kind, word),)))
        atoms.append(choices)
    head = Packet(primary.value & 15, 4)
    out = [append(append(head, x), y) for x, y in product(*atoms)]
    assert out[0] == primary
    return out[:4]
