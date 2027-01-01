"""Blind, offline recovery with a sparse inner alphabet and an optional outer code.

The mathematical one-group guarantee applies to P only. Its direct branch
must have priority over every heuristic, including legacy error correction.
No writer, candidate lists, parse trees, or original text are consulted.
"""

from __future__ import annotations

from . import meaning_message as frame
from .meaning_contrast import Contrast
from .meaning_invariant import Invariant
from .meaning_protocol import Conflict, Found, recover as legacy
from .meaning_spread import LinkProfile, MAX_GROUPS, candidates
from .meaning_text import SEED, _Profile, _pieces

GROUP_BITS = 5
GUARD = 12
DIVISOR = 1 << GUARD
PROFILES = ("P", "I", "V", "R")


class Protected(LinkProfile):
    """One local alphabet, followed by a shortened subspace code."""

    def __init__(self, p):
        super().__init__(p, GROUP_BITS)
        self.gates = Contrast(p)

    def _links(self, left, seq, right):
        return self.gates._links(left, seq, right) & self.mask


def profile(mode, p):
    if mode == "P":
        return Protected(p)
    if mode == "I":
        return Invariant(p)
    if mode == "V":
        return Contrast(p)
    if mode == "R":
        return _Profile(p, False, SEED + b"/dense198")
    raise ValueError("unknown prose code")


def _protected(p):
    if not 1 <= p.n <= MAX_GROUPS:
        return
    seq = tuple(Contrast(p).symbols(GROUP_BITS))
    found = set()
    for r in candidates(seq, GROUP_BITS, GUARD):
        msg = frame.unpack(r.data)
        if msg is None:
            continue
        n = len(seq) + (r.repair == "missing") - (r.repair == "extra")
        nbits = (
            frame.pack(msg)[1]
            + GUARD
            + GROUP_BITS
            + max(GROUP_BITS, (n - 1).bit_length())
        )
        if nbits > n * GROUP_BITS:
            continue
        if r.repair in ("clean", "change"):
            return Found(msg, "P", r.repair != "clean")
        found.add(msg)
    if len(found) > 1:
        return Conflict(tuple(sorted(found)))
    if found:
        return Found(found.pop(), "P", True)


def recover(text):
    """Try current records first, then the old self-describing formats."""
    p = _pieces(text)
    if not p.n:
        return
    strong = _protected(p)
    if strong:
        return strong
    for mode in PROFILES[1:]:
        data, residue = divmod(profile(mode, p).value(), DIVISOR)
        if residue == 0:
            msg = frame.unpack(data)
            if msg and len(p.tokens) >= 5 * (GUARD + frame.pack(msg)[1]):
                return Found(msg, mode)
    return legacy(text)


def receive_fixed(text, bits, mode="P"):
    """Read an agreed channel and length. Does NOT detect message presence.

    Every compact input, including plain text, has a value. Even P can turn
    multiple errors into a wrong message. Never use as an automatic fallback.
    """
    if type(bits) is not int or not 1 <= bits <= frame.MAX_BITS:
        raise ValueError("invalid width")
    p = _pieces(text)
    if not p.n:
        return
    if mode == "P":
        if p.n > MAX_GROUPS:
            return
        seq = tuple(Contrast(p).symbols(GROUP_BITS))
        record = next(candidates(seq, GROUP_BITS, 0, sync=False), None)
        if record:
            return record.data % (1 << bits)
        return
    return profile(mode, p).value() % (1 << bits)
