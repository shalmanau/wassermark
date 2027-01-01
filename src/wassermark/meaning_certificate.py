"""Verifiable per-document lower bounds, under a fixed linear channel.

Select a conflict-free bank of binary edits. Eliminate by the *lowest* bit
so that truncating a packet leaves all lower pivots intact. A witness is
sender-only and is never needed for extraction. Correctness is conditional
on the selected combinations being acceptable editorial alternatives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .meaning_select import Choice
from .word_payload import _indices


@dataclass(frozen=True)
class Witness:
    start: int
    check: int
    bits: int
    columns: tuple[int, ...]
    rows: tuple[tuple[int, int, int], ...]

    def choose(self, value: int, n: int | None = None):
        """One subset realizing a packet, including the empty subset if valid."""
        if n is None:
            n = self.bits
        if type(n) is not int or n < 0 or n > self.bits:
            raise ValueError("outside the certified width")
        if type(value) is not int or not 0 <= value < 1 << n:
            raise ValueError("payload does not fit")
        need = self.start ^ (value << self.check)
        selected = 0
        for bit, word, mask in self.rows:
            if bit >= self.check + n:
                break
            if (need >> bit) & 1:
                need ^= word
                selected ^= mask
        if need & ((1 << (self.check + n)) - 1):
            raise ArithmeticError("dishonest rank bound")
        return tuple(self.columns[j] for j in _indices(selected))


def _basis(choices, order, width):
    """Only keep independent edits whose physical intervals do not intersect."""
    selected = []
    basis = {}
    cap = (1 << width) - 1
    for i in order:
        c = choices[i]
        if any(choices[j].start < c.end and c.start < choices[j].end for j in selected):
            continue
        v = c.delta & cap
        mask = 1 << len(selected)
        while v:
            pivot = (v & -v).bit_length() - 1
            if pivot not in basis:
                basis[pivot] = v, mask
                selected.append(i)
                break
            word, used = basis[pivot]
            v ^= word
            mask ^= used
        if len(selected) == width:
            break
    return tuple(selected), basis


def certify(choices: Sequence[Choice], origin: int, check: int, limit: int, *, tag=0):
    """Certify arbitrary data after check fixed low bits, or return None.

    'None' is inconclusive. The greedy search deliberately ignores alternative
    overlapping paths and may underestimate the maximum rank. Here 'tag'
    includes the protocol's low check bits and any fixed format prefix.
    """
    if (
        any(type(x) is not int or x < 0 for x in (origin, check, limit, tag))
        or tag >= 1 << check
    ):
        raise ValueError("bad affine constraint")
    orders = [
        lambda c: (c.end, -c.start, c.cost),
        lambda c: (-c.start, c.end, c.cost),
        lambda c: (c.cost, c.end - c.start, c.start),
        lambda c: (c.end - c.start, c.cost, c.start),
    ]
    need = origin ^ tag
    best = None
    for key in orders:
        selected, basis = _basis(
            choices,
            sorted(range(len(choices)), key=lambda i: key(choices[i])),
            check + limit,
        )
        remainder = need & ((1 << check) - 1)
        for i in sorted(basis):
            if i >= check:
                break
            if (remainder >> i) & 1:
                remainder ^= basis[i][0]
        if remainder & ((1 << check) - 1):
            continue
        bits = 0
        while bits < limit and check + bits in basis:
            bits += 1
        score = bits, -sum(choices[i].cost for i in selected)
        if best is None or score > best[0]:
            rows = tuple((i, *basis[i]) for i in sorted(basis))
            best = score, Witness(need, check, bits, selected, rows)
    return best and best[1]
