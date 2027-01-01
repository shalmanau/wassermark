"""Fixed public post-decompression check, no extra bits over side202-B."""

from __future__ import annotations

from zlib import crc32

from wassermark.meaning_channel import GROUP_BITS, profile
from wassermark.meaning_spread import MAX_GROUPS
from wassermark.meaning_text import _pieces

from ..channel import GUARD, Writer, wire_width
from ..codec import Book, Packet
from ..joint import Joint

assert GUARD == 12


def check(message):
    return crc32(message.encode("utf-8")) % (1 << GUARD)


def approve(candidate, transmitted):
    if candidate is not None and check(candidate) == transmitted:
        return candidate


class CheckedWriter(Writer):
    def __init__(self, text, bank):
        super().__init__(text, bank)
        # Supply the 12 bits in our packet, so the parent appends only r.
        self.offset = self.pr.layer.r

    def send(self, packet, message):
        frame = Packet(
            (packet.value << GUARD) | check(message), packet.width + GUARD, packet.refs
        )
        return self.choose(frame)


def inspect(text):
    """Return before/after for auditing, from exactly one article input."""
    p = _pieces(text)
    if not 1 <= p.n <= MAX_GROUPS:
        return None, None
    pr = profile("P", p)
    result = pr.layer.locate(pr.value())
    if not result:
        return None, None
    word, _ = result
    payload, given = divmod(word >> pr.layer.r, 1 << GUARD)
    candidate = Joint(Book(text)).unpack(payload)
    if not candidate:
        return None, None
    width = wire_width(payload, candidate, "joint") + GUARD + pr.layer.r
    if width > p.n * GROUP_BITS:
        return None, None
    return candidate, approve(candidate, given)


def read(text):
    return inspect(text)[1]
