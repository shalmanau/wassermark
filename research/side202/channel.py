"""One fixed protected channel for the plain, rank and bucket source codes."""

from __future__ import annotations

from dataclasses import replace

from wassermark import meaning_message
from wassermark.meaning_boundary import columns
from wassermark.meaning_channel import GROUP_BITS, profile
from wassermark.meaning_select import select
from wassermark.meaning_spread import MAX_GROUPS
from wassermark.meaning_text import _pieces, apply
from wassermark.meaning_reviewcost import ReviewCost, surcharge

from .codec import BITS, Book, Packet
from .joint import LANE, Joint, fields

GUARD = 12  # frozen S202 envelope, independent of later automatic profiles
METHODS = ("full", "rank", "hybrid")


def plain(message):
    packet = meaning_message.pack(message)
    return Packet(*packet) if packet else None


def source(book, message, method):
    if method == "full":
        return plain(message)
    if method not in METHODS:
        raise ValueError(method)
    return book.pack(message, rank=method == "rank")


def wire_width(value, message, method):
    if method == "full":
        return meaning_message.pack(message)[1]
    if value & 1 == 0:
        return 1 + meaning_message.pack(message)[1]
    label = 2 if method == "rank" else 4
    if value & 3 == 1:
        return 2 + label + BITS[(value >> 2) & 3]
    if method == "joint":
        _, _, _, lane, bits, _ = fields(value)
        return 8 + LANE[lane][1] + bits
    first = label + BITS[(value >> 4) & 3]
    return 4 + first + label + BITS[(value >> (4 + first)) & 3]


def read(text, method="hybrid"):
    """Read the agreed public codec from the marked article alone."""
    if method not in (*METHODS, "joint"):
        raise ValueError(method)
    p = _pieces(text)
    if not 1 <= p.n <= MAX_GROUPS:
        return
    pr = profile("P", p)
    result = pr.layer.locate(pr.value())
    if not result:
        return
    corrected, _ = result
    offset = pr.layer.r + GUARD
    if corrected % (1 << offset):
        return
    value = corrected >> offset
    if method == "full":
        msg = meaning_message.unpack(value)
    elif method == "joint":
        msg = Joint(Book(text)).unpack(value)
    else:
        msg = Book(text).unpack(value, rank=method == "rank")
    if msg and wire_width(value, msg, method) + offset <= p.n * GROUP_BITS:
        return msg


class Writer:
    """No changes to the main editor. One existing selector call per packet."""

    def __init__(self, text, bank):
        self.text = text
        self.bank = bank
        self.style = ReviewCost(text)
        self.p = _pieces(text)
        self.pr = profile("P", self.p)
        self.initial = self.pr.value()
        self.offset = GUARD + self.pr.layer.r

    def choose(self, packet):
        width = packet.width + self.offset
        if width > GROUP_BITS * self.p.n:
            return
        target = (self.initial ^ (packet.value << self.offset)) % (1 << width)
        choices, variants = columns(self.pr, self.bank, width)
        weights = [
            replace(c, cost=round(c.cost + self.style.local(e) + surcharge(e.kind), 4))
            for c, e in zip(choices, variants, strict=True)
        ]
        take = select(weights, target, width)
        if take is None:
            return
        edits = tuple(variants[i] for i in take)
        marked = apply(self.text, edits)
        observed = profile("P", _pieces(marked)).value() % (1 << width)
        assert observed == packet.value << self.offset
        return marked, edits
