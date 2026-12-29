"""Deterministic 16-bit construction for the S31-F4+ geographical example.

Rows use global indices in the S29 dictionary. Neither the order of the
rows nor the initial coloring needs randomness. No marked examples are read.
"""
from collections import Counter
from collections.abc import Iterator


M = 65536
NORTH, SOUTH = 672, 3472
HIGH_S, LOW_S = 590, 69
HIGH_N, LOW_N = 1366, 29
BOUNDARY = LOW_S * 198
COLORS = HIGH_N + LOW_N


def _south():
    for low in range(LOW_S):
        for j in range(198):
            yield HIGH_S + low, (198 * low + j) % HIGH_S
    for distance in range(1, 89):
        for x in range(HIGH_S):
            if distance == 1 and x < 92 and x % 2 == 0:
                continue
            yield x, (x + distance) % HIGH_S


def _initial(pass_index):
    """Spread short color classes among the high-high edges only."""
    low = high = 0
    for i in range(M):
        if i == BOUNDARY + pass_index + 38 * low and low < LOW_N * 46:
            yield HIGH_N + low % LOW_N
            low += 1
        else:
            cycle, color = divmod(high, HIGH_N)
            yield (color + pass_index * cycle) % HIGH_N
            high += 1
    if (high, low) != (47 * HIGH_N, 46 * LOW_N):
        raise ArithmeticError("Unbalanced initial coloring")


def _color(features, pass_index):
    """Each equal feature forbids an equal color; exchange conflicts away."""
    assignment = list(_initial(pass_index))
    counts = [Counter() for _ in range(COLORS)]
    for color, row in zip(assignment, features, strict=True):
        counts[color].update(row)

    cursor = BOUNDARY
    swaps = probes = 0
    for x, row in enumerate(features):
        a = assignment[x]
        if all(counts[a][v] == 1 for v in row):
            continue
        for _ in range(M - BOUNDARY):
            probes += 1
            y = cursor
            cursor += 1
            if cursor == M:
                cursor = BOUNDARY
            b = assignment[y]
            # A high color can take any edge. Only high-high edges are
            # permitted to move into a low color.
            if b >= HIGH_N or any(counts[b][v] for v in row):
                continue
            if any(counts[a][v] for v in features[y]):
                continue
            assignment[x], assignment[y] = b, a
            counts[a].subtract(row)
            counts[a].update(features[y])
            counts[b].subtract(features[y])
            counts[b].update(row)
            swaps += 1
            break
        else:
            raise ArithmeticError("No compatible exchange")
    return assignment, dict(swaps=swaps, probes=probes)


def build():
    edges = list(_south())
    first, a = _color(edges, 0)
    # Negative labels separate the first northern role from southern IDs.
    second, b = _color([(x, y, -1 - c) for (x, y), c in zip(edges, first, strict=True)], 1)
    rows = [(NORTH + i, NORTH + 1400 + j, SOUTH + x, SOUTH + y)
            for i, j, (x, y) in zip(first, second, edges, strict=True)]
    return rows, (a, b)


def positions() -> Iterator[tuple[int, int, int, int]]:
    """One S29 row per number in range(65536), using the 672…4131 block."""
    yield from build()[0]
