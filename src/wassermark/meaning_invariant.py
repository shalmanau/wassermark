"""Sparse, contrastively selected observables for the prose code (I194).

The static gates choose which word and directed edge identities to count.
Changing an unobserved region has exactly zero effect on the reading if
group boundaries are preserved and no observed edge appears or disappears.
This is a projection, not a message format or a proof of semantic equivalence.
"""

from __future__ import annotations

import json
from importlib.resources import files

from .meaning_skeleton import Skeleton
from .meaning_text import SEED, _digest

_RULES = frozenset(json.loads(files(__package__).joinpath("meaning_invariant.json").read_bytes()))


def _shape(word):
    if not word:
        return "!"
    if word.isdecimal():
        return "#"
    if word.isascii():
        return "A"
    return str(len(word)) if len(word) < 4 else "X"


def _label(word):
    return "#" if word.isdecimal() else word


def _active(a, b):
    """Allow a directed edge only once, even if several gates fire."""
    u, v = _label(a), _label(b)
    if "R" + u in _RULES or "L" + v in _RULES:
        return True
    x, y = _shape(a), _shape(b)
    if "T" + x + y in _RULES or "P" + y + u in _RULES or "Q" + x + v in _RULES:
        return True
    if len(a) > 4 and "S" + a[-3:] in _RULES:
        return True
    if len(b) > 4 and "U" + b[-3:] in _RULES:
        return True
    if len(a) > 3 and len(b) > 3:
        return (
            ("A" in _RULES and a[-1] == b[-1])
            or ("B" in _RULES and a[-2:] == b[-2:])
            or ("I" in _RULES and a[:2] == b[:2])
        )
    return False


def links(key, left, seq, right):
    """XOR of gated nodes and edges. The unchanged right endpoint cancels in a delta."""
    value = 0
    for word in (*seq, right):
        if word and "W" + _label(word) in _RULES:
            value ^= _digest(key, b"node:" + word.encode())
        if _active(left, word):
            value ^= _digest(key, b"edge:" + left.encode() + b"\0" + word.encode())
        left = word
    return value


class Invariant(Skeleton):
    """Grouped projection with the same change-of-span interface as Junction."""

    def __init__(self, p, key=SEED):
        super().__init__(p, key + b"/invariant194")

    def _links(self, left, seq, right):
        return links(self.key, left, seq, right)

    def symbols(self, bits):
        """One low-bit symbol per group, suitable for a separate outer code."""
        if type(bits) is not int or bits < 1:
            raise ValueError("positive symbol size required")
        p = self.p
        mask = (1 << bits) - 1
        first = 0
        for j in range(1, len(p.tokens)):
            if p.groups[j] != p.groups[first]:
                yield self._links("", p.tokens[first:j], "") & mask
                first = j
        if p.n:
            yield self._links("", p.tokens[first:], "") & mask

    def read(self):
        raise NotImplementedError("Apply an explicit message format to Invariant.value()")
