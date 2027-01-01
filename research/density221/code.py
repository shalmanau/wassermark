"""Checked payloads in the graph sum. Exact reachability, including missing messages."""

from functools import lru_cache

from research.landmark214.graph import available, separated
from research.landmark214.check import restrict, exact
from research.mixtures212.probe import materialize, project, write
from research.mixtures212.voices import entries
from wassermark.meaning_text import Edit, apply

TAGS = {8: 0, 16: 0xA7}


def read(text, reader, bits):
    charge = reader.read(text)
    if charge is not None and charge & 255 == TAGS[bits]:
        return (charge >> 8) & ((1 << bits) - 1)


def legal(doc, groups, width):
    return restrict(
        doc, [[v for v in group if not v.drift] for group in project(groups, width)]
    )


@lru_cache(maxsize=1)
def _lookup():
    import numpy as np

    # Bit j of a byte moves to bit j XOR d.
    return np.array(
        [
            [sum(((k >> j) & 1) << (j ^ d) for j in range(8)) for k in range(256)]
            for d in range(8)
        ],
        dtype=np.uint8,
    )


def shift(bytes_, d):
    """XOR by d permutes the corners of a binary cube. Flip axes and reorder the last byte."""
    key = tuple(
        slice(None, None, -1 if b == "1" else 1) for b in f"{d >> 3:0{bytes_.ndim}b}"
    )
    view = bytes_[key]
    return view if not d & 7 else _lookup()[d & 7][view]


def reachable(groups, width):
    """All reachable sums as a packed bitset. Retain the layers for witness reconstruction."""
    import numpy as np

    if not 8 <= width <= 24 or not all(groups):
        raise ValueError("Invalid byte geometry")
    origin = 0
    selected = []
    moves = []
    for i, group in enumerate(groups):
        order = sorted(group, key=lambda v: v.cost)
        base = order[0]
        origin ^= base.original
        selected.append(base)
        choices = {}
        for item in order:
            choices.setdefault(base.original ^ item.original, item)
        if len(choices) > 1:
            moves.append((i, choices))
    # Prefer changes in cheaper rows during backtracking.
    moves.sort(key=lambda pair: min(v.cost for d, v in pair[1].items() if d))
    current = np.zeros((2,) * (width - 3), dtype=np.uint8)
    current.flat[origin >> 3] = 1 << (origin & 7)
    layers = []
    for i, choices in moves:
        prior = current
        layers.append((i, choices, prior.ravel()))
        current = prior.copy()
        for d in choices:
            if d:
                current |= shift(prior, d)

    bitmap = current.reshape(-1, 32)

    def count(tag):
        return int(np.count_nonzero(bitmap[:, tag >> 3] & (1 << (tag & 7))))

    def back(target):
        if not (int(current.flat[target >> 3]) & (1 << (target & 7))):
            return
        take = selected.copy()
        for i, choices, prior in reversed(layers):
            for d, entry in choices.items():
                k = target ^ d
                if int(prior[k >> 3]) & (1 << (k & 7)):
                    take[i] = entry
                    target = k
                    break
            else:
                raise RuntimeError("unreachable preceding sum")
        assert target == origin
        return take

    return count, back


def choose(groups, bits, payload):
    width = bits + 8
    target = (payload << 8) | TAGS[bits]
    if bits == 8:
        _, back = exact(groups, width)
        return sum(
            back((x << 8) | TAGS[bits]) is not None for x in range(1 << bits)
        ), back(target)
    count, back = reachable(groups, width)
    dp = back(target)
    found = write(groups, target, width, False) if dp else None
    if found and sum(v.cost for v in found) < sum(v.cost for v in dp):
        dp = found
    return count(TAGS[bits]), dp


def deliver(doc, reader, bits, payload, *, groups=None):
    if bits not in TAGS or not 0 <= payload < 1 << bits:
        raise ValueError("Invalid message")
    groups = legal(
        doc, groups if groups is not None else available(doc, reader), bits + 8
    )
    if not groups or not all(groups):
        return None, dict(blocked=sum(not g for g in groups), count=0)
    count, found = choose(groups, bits, payload)
    if not found or not separated(doc, found):
        return None, dict(count=count)
    marked = materialize(doc, found, 0)
    ops = []
    for (vs, _, _), v in zip(entries(doc), found, strict=True):
        if v.j:
            candidate = vs[v.j]
            ops.extend(Edit(**e) for e in candidate.get("ops", [candidate["edit"]]))
    if apply(doc["text"], ops) != marked or any(
        read(materialize(doc, found, m), reader, bits) != payload for m in (0, -1)
    ):
        raise ValueError("Failed to verify the generated text")
    return marked, dict(
        count=count,
        edits=len(ops),
        cost=sum(v.cost for v in found),
        choices=[v.j for v in found],
        changes=[[e.start, e.end, len(e.text)] for e in ops],
    )
