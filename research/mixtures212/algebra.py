"""Finite sender-side mixture channels over a binary observation alphabet."""

from functools import reduce
from operator import xor


def extend(base, x):
    """Reduced row-echelon basis, represented by a tuple of nonzero integers."""
    for r in base:
        x = min(x, x ^ r)
    if not x:
        return base
    return tuple(sorted([min(r, r ^ x) for r in base] + [x], reverse=True))


def span(columns):
    return reduce(extend, columns, ())


def spaces(rows, max_rank):
    """Find every minimal subspace containing one allowed noise per row.

    A row is a nonempty collection of possible deltas. If no option lies
    in the current space then any solution must contain one extension.
    The returned collection need not suffice for a target payload. A
    larger subspace may admit cheaper or more useful clean edits.
    """
    rows = {frozenset(row) for row in rows}
    assert all(rows)
    start = span(next(iter(row)) for row in rows if len(row) == 1)
    pending = [start]
    known = {start}
    winners = []
    while pending:
        b = pending.pop()
        if len(b) > max_rank or any(all(extend(b, x) == b for x in a) for a in winners):
            continue
        best = None
        for row in rows:
            if 0 in row:
                continue
            add = {extend(b, x) for x in row}
            if b in add:
                continue
            if best is None or len(add) < len(best):
                best = add
                if len(best) == 1:
                    break
        if best is None:
            winners = [a for a in winners if not all(extend(a, x) == a for x in b)]
            winners.append(b)
        elif len(b) < max_rank:
            pending.extend(sorted(best - known))
            known.update(best)
    return sorted(winners, key=lambda a: (len(a), a))


def spectrum(columns):
    """Weights of all characters on the attainable image (multiplicity one)."""
    basis = {}
    changes = []
    for x in columns:
        word = 0
        while x:
            m = x.bit_length() - 1
            if m not in basis:
                basis[m] = (x, 1 << len(basis))
            pivot, symbol = basis[m]
            x ^= pivot
            word ^= symbol
        changes.append(word)
    # Walsh transform of the histogram yields n - 2*weight for each character.
    counts = [0] * (1 << len(basis))
    for k in changes:
        counts[k] += 1
    step = 1
    while step < len(counts):
        for j in range(0, len(counts), step * 2):
            for i in range(j, j + step):
                a, b = counts[i], counts[i + step]
                counts[i], counts[i + step] = a + b, a - b
        step *= 2
    return [(len(changes) - v) // 2 for v in counts]


def success(
    columns, probabilities=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
):
    weights = spectrum(columns)
    from collections import Counter

    freq = Counter(weights)
    return {
        f"{p:g}": sum(n * (1 - 2 * p) ** w for w, n in freq.items()) / len(weights)
        for p in probabilities
    }


def parity(values):
    return reduce(xor, values, 0)
