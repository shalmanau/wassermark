"""S196-D. Two checks over a multiset of self-addressed groups.

For any number of changes affecting one address the check difference is
(d, a*d); d=0 also means the payload did not change. Deletion or insertion
of a complete group is a special case. No sentence ordinal is transmitted.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import shake_128

from .meaning_spread import Layer, LinkProfile, Reading, HIGH
from .meaning_text import SEED, _pieces, words


@lru_cache(maxsize=24)
def _layers(b, m, sparse):
    if not 2 <= b <= m <= 8:
        raise ValueError("use 2 <= b <= m <= 8")
    return Layer(1 << m, b, SEED + b"/endpoint/v1/" + bytes((int(sparse),)))


@lru_cache(maxsize=24)
def _corrections(layer):
    options = {0: 0}
    mask = (1 << layer.r) - 1
    for a in range(layer.n):
        for d in range(1, 1 << layer.b):
            col = layer.column(a, d)
            options[col & mask] = col
    return options


def address(word, m):
    return shake_128(b"wassermark/ending:" + word.encode()).digest(1)[0] & (
        (1 << m) - 1
    )


def decode(layer, value):
    err = _corrections(layer).get(value & ((1 << layer.r) - 1))
    if err is not None:
        return Reading((value ^ err) >> layer.r, "address" if err else "clean")


class Anchored(LinkProfile):
    """Use only the last normalised word for the address, never for framing."""

    def __init__(self, p, b=5, m=6, *, sparse=False):
        if not p.n:
            raise ValueError("empty text")
        self.p = p
        self.n = p.n
        self.protected = True
        self.layer = _layers(b, m, sparse)
        self.mask = (1 << b) - 1
        self.offset = self.layer.offset
        self.sparse = sparse
        if sparse:
            from .meaning_invariant import Invariant

            self._gates = Invariant(p)
        endings = [j for j in range(1, len(p.tokens)) if p.groups[j - 1] != p.groups[j]]
        self.boundaries = (0, *endings, len(p.tokens))
        self.addresses = tuple(
            address(p.tokens[end - 1], m) for end in self.boundaries[1:]
        )
        self.charges = tuple(self.symbols())
        self.terms = tuple(
            self.layer.column(a, x)
            for a, x in zip(self.addresses, self.charges, strict=True)
        )
        self.total = self.offset
        for term in self.terms:
            self.total ^= term

    def _links(self, left, seq, right):
        if self.sparse:
            return self._gates._links(left, seq, right) & self.mask
        return super()._links(left, seq, right)

    def _symbol(self, i, v):
        # The superclass's delta returns the unaddressed local charge difference.
        return v

    def value(self):
        return self.total

    def delta(self, e):
        local = super().delta(e)
        if not local:
            return None
        a, end, d = local
        i = self.p.groups[a]
        stop = self.boundaries[i + 1]
        m = self.layer.m
        addr = self.addresses[i]
        if e.end == self.p.ends[stop - 1]:
            addr = address(words(e.text)[-1], m)
        if addr != self.addresses[i]:
            # Readdressing a group changes the action of *all* its other edits.
            # Reserve the group even if its own charge happens to stay fixed.
            return (
                self.boundaries[i],
                stop,
                self.terms[i] ^ self.layer.column(addr, self.charges[i] ^ d),
            )
        return a, end, self.layer.column(addr, d)

    def columns(self, bank, width):
        from .meaning_select import Choice

        choices, variants = [], []
        for e in bank:
            part = self.delta(e)
            if not part:
                continue
            a, b, d = part
            if v := d & ((1 << width) - 1):
                choices.append(Choice(a, b, v, e.cost))
                variants.append(e)
        return choices, variants

    def readings(self, guard=12, *, retry=False):
        """One guaranteed local-address reading; optional list extension."""
        if not 0 <= guard <= HIGH:
            raise ValueError("invalid guard")
        mask = (1 << guard) - 1
        found = decode(self.layer, self.total)
        if found is not None and not found.data & mask:
            yield Reading(found.data >> guard, found.repair)
        if retry:
            for term in set(self.terms):
                if not term:
                    continue
                missing = decode(self.layer, self.total ^ term)
                if missing is not None and not missing.data & mask:
                    yield Reading(missing.data >> guard, "list")


def read_fixed(text, bits, guard=12, b=5, m=6, *, sparse=False, retry=False):
    if not 1 <= bits <= HIGH - guard:
        raise ValueError("invalid width")
    p = _pieces(text)
    if not p.n:
        return None
    pr = Anchored(p, b, m, sparse=sparse)
    results = {}
    for r in pr.readings(guard, retry=retry):
        data = r.data & ((1 << bits) - 1)
        if r.repair != "list":
            return data
        results[data] = True
    if len(results) == 1:
        return next(iter(results))
