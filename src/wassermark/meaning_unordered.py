"""Optional 16-bit data in a multiset of phrases (S205, CPU).

The research scripts reuse these bounded search routines. The receiver
only needs the ladder decoder and the chosen format, never this module.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from math import log2
import re
from .meaning_boundary import columns
from .meaning_ladder import BITS, COLUMNS, GUARD, Unordered, fold, project, read16
from .meaning_reviewcost import ReviewCost, surcharge
from .meaning_select import _residual, Choice, select
from .meaning_text import CannotWrite, Encoded, _pieces, apply
from .word_payload import BinaryBasis, _indices


@dataclass(frozen=True)
class Option:
    step: int
    cost: float
    edits: tuple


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


def grouped(buckets, goal, n):
    ops = []
    table = []
    for i, group in enumerate(buckets):
        for item in group:
            if not item.edits:
                continue
            table.append(Choice(i, i + 1, item.step, item.cost))
            ops.append(item.edits)
    chosen = select(table, goal, n)
    if chosen:
        return [e for j in chosen for e in ops[j]]


def encode(text, geometry, width, message, depth, budget, improve=False):
    origin, buckets = geometry
    check = GUARD + BITS * depth
    n = width + check
    if sum(log2(len(g)) for g in buckets) + 6 < n:
        return
    opts = [
        [replace(op, step=project(op.step, depth)) for op in group] for group in buckets
    ]
    goal = (project(origin, depth) ^ (message << check)) % (1 << n)
    edits = solve(opts, goal, n, budget)
    if improve:
        style = ReviewCost(text)
        second = grouped(opts, goal, n)
        if second and (
            not edits
            or style.price(sorted(second, key=lambda e: e.start))
            < style.price(sorted(edits, key=lambda e: e.start))
        ):
            edits = second
    if edits:
        return apply(text, edits), sorted(edits, key=lambda e: e.start)


def send16(text, message, bank):
    """Prefer a two-symbol parity repair at modest cost; never drop below one."""
    if not re.fullmatch(r"[a-f0-9]{4}", message):
        raise CannotWrite("Для 16 бит введите 4 цифры от 0 до 9 или буквы от a до f.")
    p = _pieces(text)
    if not p.n or not bank:
        return
    inner = Unordered(p)
    state = local_options(text, bank, p, tuple(inner.symbols()), inner, COLUMNS, fold)
    offers = []
    risk = ReviewCost(text)
    for d in (1, 2):
        packet = encode(text, state, 16, int(message, 16), d, 17, True)
        if packet:
            marked, ops = packet
            result = read16(marked)
            if result and result.message == message and not result.corrected:
                fee = risk.price(ops) - (22 if d == 2 else 0)
                offers.append(
                    (fee, Encoded(marked, tuple(ops), True, 16 + GUARD + d * BITS))
                )
    return min(offers, key=lambda q: q[0])[1] if offers else None


def hide16(editor, text, message, progress=None, preserve=()):
    from .meaning_native import outside, prepare, propose, safe_bank, preserve_speech

    pools = propose(editor, text, **({"progress": progress} if progress else {}))
    bank = prepare(text, (e for group in pools.values() for e in group))
    if preserve:
        bank = outside(bank, preserve, text=text)
    packet = send16(text, message, preserve_speech(text, safe_bank(text, bank)))
    if packet:
        return packet
    raise CannotWrite(
        "Не хватило подходящих формулировок для защиты от удаления фразы. Добавьте текст или выберите автоматическую запись."
    )
