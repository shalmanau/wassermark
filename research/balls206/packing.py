"""Intersect admissible edit spans with the existing decoder's radius-one cells."""

from random import Random

from wassermark.meaning_select import _residual
from wassermark.word_payload import BinaryBasis, _indices
from wassermark.meaning_reviewcost import surcharge


def ball(pr, width):
    layer = pr.layer
    mask = (1 << width) - 1
    return tuple(
        tuple(layer.column(i, 1 << j) & mask for j in range(layer.b))
        for i in range(layer.n)
    )


def effects(basis, blocks):
    """Yield (residual syndrome, pivot support, affected group)."""
    yield 0, 0, None
    for i, block in enumerate(blocks):
        values = [(0, 0)]
        for col in block:
            v, w = _residual(basis.pivots, col)
            values.extend([(x ^ v, y ^ w) for x, y in values])
        for x, y in values[1:]:
            yield x, y, i


def independent(order, options):
    basis = BinaryBasis()
    blocked = selected = 0
    for j in order:
        c = options[j]
        segment = ((1 << (c.end - c.start)) - 1) << c.start
        if not segment & blocked and basis.add(c.delta, j):
            blocked |= segment
            selected |= 1 << j
    return basis, selected


def best(options, edits, need, blocks, style, tries=5, depth=1):
    """Bounded search. Even after exact syndrome matching verify all overlaps."""
    if not options:
        return
    cost = [
        round(c.cost + style.local(e) + surcharge(e.kind), 4)
        for c, e in zip(options, edits)
    ]
    indices = list(range(len(options)))
    chronological = sorted(indices, key=lambda j: options[j].start)
    cheap = sorted(indices, key=lambda j: cost[j])
    rng = Random(206123)
    seen = set()
    candidates = {}
    score_limit = float("inf")
    segments = [((1 << (c.end - c.start)) - 1) << c.start for c in options]

    def consider(mask, i):
        nonlocal score_limit
        if not mask or mask in candidates:
            return
        used = 0
        score = 0
        for j in _indices(mask):
            if segments[j] & used:
                return
            score += cost[j]
            if score > score_limit:
                return
            used |= segments[j]
        candidates[mask] = (score, i)
        if len(candidates) >= 48:
            first = sorted(candidates, key=lambda x: candidates[x][0])[:16]
            score_limit = candidates[first[-1]][0]
            filt = set(first)
            for x in list(candidates):
                if x not in filt:
                    del candidates[x]

    for k in range(tries):
        if k == 0:
            order = cheap
        elif k == 1:
            order = sorted(cheap, key=lambda j: options[j].end)
        else:
            order = sorted(cheap, key=lambda j: cost[j] * (0.15 + rng.random()))
        base, selected = independent(order, options)
        if selected in seen:
            continue
        seen.add(selected)
        remainder, point = _residual(base.pivots, need)
        free = []
        for j in cheap:
            bit = 1 << j
            if selected & bit:
                continue
            val, loc = _residual(base.pivots, options[j].delta)
            free.append((val, loc ^ bit))
        # Bucket the few inexpensive extra edits if needed. The virtual
        # correction uses no text span and can overlap any real edit.
        table = {remainder: [point]}
        if depth:
            for j, (v, loc) in enumerate(free):
                table.setdefault(v ^ remainder, []).append(point ^ loc)
                if depth >= 2 and j < 36 and not candidates:
                    for w, m in free[:j]:
                        table.setdefault(w ^ v ^ remainder, []).append(point ^ loc ^ m)
        for v, mask, idx in effects(base, blocks):
            for x in table.get(v, ()):
                consider(x ^ mask, idx)

    def proposals():
        for mask, (_, i) in candidates.items():
            choice = tuple(edits[j] for j in chronological if (mask >> j) & 1)
            yield (style.price(choice), choice, i)

    return min(proposals(), key=lambda x: x[0], default=None)
