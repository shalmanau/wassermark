"""Solve local alternatives before combining sentence colours for S194."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import log2

from wassermark.meaning_boundary import columns
from wassermark.meaning_orbit import BITS, COLUMNS, Local, fold, symbols
from wassermark.meaning_reviewcost import ReviewCost, surcharge
from wassermark.meaning_select import _residual
from wassermark.meaning_text import Encoded, _pieces, apply
from wassermark.word_payload import BinaryBasis, _indices


@dataclass(frozen=True)
class Option:
    step: int
    cost: float
    edits: tuple


def alternatives(text, bank):
    """Each group's DP has only 128 states. Keep cheapest path per colour."""
    p = _pieces(text)
    seq = tuple(symbols(p))
    return local_options(text, bank, p, seq, Local(p), COLUMNS, fold)


def local_options(text, bank, p, seq, pr, labels, reduce):
    """Enumerate local alternatives for any 7-bit nonlinear group alphabet."""
    moves, changes = columns(pr, bank, BITS)
    style = ReviewCost(text)
    groups = defaultdict(list)
    for c, e in zip(moves, changes, strict=True):
        groups[p.groups[c.start // 2]].append((c, e))
    buckets = []
    for i, changes in sorted(groups.items()):
        ordered = sorted(changes, key=lambda pair: pair[0].end)
        memory = [{0: (0.0, ())}]
        ends = []
        for c, e in ordered:
            options = memory[-1].copy()
            cost = e.cost + style.local(e) + surcharge(e.kind)
            for x, (price, edits) in memory[bisect_right(ends, c.start)].items():
                y = x ^ c.delta
                if y not in options or price + cost < options[y][0]:
                    options[y] = price + cost, edits + (e,)
            memory.append(options)
            ends.append(c.end)
        zero = labels[seq[i]]
        choices = [
            Option(zero ^ labels[seq[i] ^ d], price, edits)
            for d, (price, edits) in memory[-1].items()
        ]
        if len(choices) > 1:
            buckets.append(sorted(choices, key=lambda op: op.cost))
    return reduce(seq), buckets


def _options(rows):
    # Return the combined choice as a mixed-radix integer.
    def walk(i, val, idx):
        if i == len(rows):
            yield val, idx
            return
        group = rows[i]
        start = idx * len(group)
        for j, v in enumerate(group):
            yield from walk(i + 1, val ^ v, start + j)

    return walk(0, 0, 0)


def _indices_of(rows, index):
    for group in reversed(rows):
        index, j = divmod(index, len(group))
        yield group[j]


def solve(buckets, target, width, budget=18):
    """Small-table reference solver: binary choices + standard two-list join.

    Not an optimal cost solver. Restrict large lists, never report a truncated
    search as a converse. A completion is checked on the actual received text.
    """
    if not target:
        return ()
    mask = (1 << width) - 1
    binary, rest = [], []
    for group in buckets:
        if len(group) == 2:
            binary.append(group[1])
        else:
            rest.append(group)
    basis = BinaryBasis()
    for i, op in enumerate(binary):
        basis.add(op.step & mask, i)
    need, origin = _residual(basis.pivots, target)
    if need == 0:
        return tuple(e for i in _indices(origin) for e in binary[i].edits)
    d = width - basis.rank
    if d > 2 * budget + 6:
        return
    limit = 1 << min(budget, (d + 1) // 2 + 2)
    a, b = [], []
    la = lb = 1
    for g in sorted(rest, key=lambda g: -len(g)):
        if la > lb:
            a, b = b, a
            la, lb = lb, la
        group = g[: limit // la]
        if len(group) < 2:
            break
        a.append(group)
        la *= len(group)
    if la * lb < (1 << max(0, d - 6)):
        return

    def values(groups):
        return [
            [_residual(basis.pivots, op.step & mask)[0] for op in g] for g in groups
        ]

    table = dict(_options(values(a)))
    result = None
    for val, index in _options(values(b)):
        other = table.get(need ^ val)
        if other is None:
            continue
        take = list(_indices_of(a, other)) + list(_indices_of(b, index))
        residue = target
        for op in take:
            residue ^= op.step & mask
        rem, base = _residual(basis.pivots, residue)
        assert not rem
        take.extend(binary[i] for i in _indices(base))
        cost = sum(op.cost for op in take)
        if result is None or cost < result[0]:
            result = cost, tuple(e for op in take for e in op.edits)
    if result:
        return result[1]


def write(text, geometry, channel, payload, budget=18):
    origin, buckets = geometry
    target = (origin ^ channel.frame(payload)) & ((1 << channel.width) - 1)
    if sum(log2(len(g)) for g in buckets) + 6 < channel.width:
        return
    edits = solve(buckets, target, channel.width, budget)
    if not edits:
        return
    marked = apply(text, edits)
    assert channel.read(marked) == (payload, False)
    return Encoded(
        marked, tuple(sorted(edits, key=lambda e: e.start)), True, channel.width
    )
