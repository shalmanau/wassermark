"""S31-F6. Four deterministic component tables and an exact rational mixture.

The sample() helper illustrates the law with an injected integer RNG.
The minimax theorem assumes ideal uniform random choices. A public test
seed is only for replay and does not provide operational confidentiality.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import comb


@dataclass(frozen=True)
class Parameters:
    north: int
    south: int
    messages: int
    start: int
    colors: tuple[int, int]
    vertices: tuple[int, int]

    @property
    def goal(self):
        q, r = self.north - 2, self.south - 2
        den = (q + 2) * (r - 1) + 4 * q
        k = self.messages - 1
        return (Fraction(2 * k * (r - 1), den), Fraction(2 * k * q, den),
                Fraction(12 * k, r * den))


PARAMS = {
    8: Parameters(460, 140, 256, 72, (120, 128), (104, 128)),
    16: Parameters(2800, 660, 65536, 672, (1379, 1380), (658, 660)),
}


def moment(edges, vertices):
    """Average number of additional incident edges at a random endpoint."""
    d, rest = divmod(edges, vertices)
    return Fraction(vertices * d * (d - 1) + 2 * rest * d, edges)


def soft_goal(bits):
    """Equal mass per eligible rival set for the separate S31-F5 task."""
    p = PARAMS[bits]
    q, r = p.north - 2, p.south - 2
    z = (p.messages - 1) / (1 + Fraction(4, q - 1) + Fraction(4, r - 1))
    return 2 * z / (q - 1), 2 * z / (r - 1), z / (comb(q, 2) * comb(r, 2))


def weights(bits, *, soft=False):
    """Probability of the first option in each of two independent choices."""
    p = PARAMS[bits]
    n, s, _ = soft_goal(bits) if soft else p.goal

    def choose(goal, mass, counts):
        x, y = (moment(mass, c) for c in counts)
        prob = (goal - y) / (x - y)
        if not 0 <= prob <= 1:
            raise ArithmeticError("Target moment outside the segment")
        return prob

    return choose(n, p.messages, p.colors), choose(s, 2 * p.messages, p.vertices)


def _graph(m, vertices):
    d, rest = divmod(2 * m, vertices)
    half = vertices // 2
    if vertices % 2 or d > vertices - 3:
        raise ValueError("This construction needs even size and spare distances")
    for step in range(1, d // 2 + 1):
        for i in range(vertices):
            yield i, (i + step) % vertices
    if d % 2:
        for i in range(half):
            yield i, i + half
    for i in range(rest // 2):
        yield i, i + half - d % 2


def _paint(features, count, turn):
    """Balanced coloring by deterministic switches, without forced large colors."""
    m = len(features)
    assignment = []
    counts = [Counter() for _ in range(count)]
    for i, row in enumerate(features):
        cycle, pos = divmod(i, count)
        color = (pos + cycle * turn) % count
        counts[color].update(row)
        assignment.append(color)

    cursor = steps = changes = 0
    for i, row in enumerate(features):
        a = assignment[i]
        if all(counts[a][x] == 1 for x in row):
            continue
        for _ in range(m):
            j = cursor
            cursor = (cursor + 1) % m
            steps += 1
            b = assignment[j]
            if any(counts[b][x] for x in row):
                continue
            if any(counts[a][x] for x in features[j]):
                continue
            counts[a].subtract(row)
            counts[a].update(features[j])
            counts[b].subtract(features[j])
            counts[b].update(row)
            assignment[i], assignment[j] = b, a
            changes += 1
            break
        else:
            raise ArithmeticError("Insufficient exchange candidates")
    return assignment, dict(swaps=changes, probes=steps)


def component(bits, colors, vertices):
    """Construct one component using local labels per hemisphere."""
    p = PARAMS[bits]
    if colors not in p.colors or vertices not in p.vertices:
        raise ValueError("Unexpected component sizes")
    edges = list(_graph(p.messages, vertices))
    first, a = _paint(edges, colors, 0)
    second, b = _paint([(x, y, -1 - c) for (x, y), c in zip(edges, first, strict=True)],
                       colors, 1)
    return [(u, p.north // 2 + v, x, y)
            for u, v, (x, y) in zip(first, second, edges, strict=True)], [a, b]


def sample(bits, rng, *, soft=False):
    """A full illustrative S29 table; input compatible with random.Random."""
    p = PARAMS[bits]
    pc, ps = weights(bits, soft=soft)

    def option(values, prob):
        return values[0] if rng.randrange(prob.denominator) < prob.numerator else values[1]

    rows, _ = component(bits, option(p.colors, pc), option(p.vertices, ps))
    north = list(range(p.start, p.start + p.north))
    south = list(range(p.start + p.north, p.start + p.north + p.south))
    rng.shuffle(north)
    rng.shuffle(south)
    rng.shuffle(rows)
    swap_n, swap_s = rng.randrange(2), rng.randrange(2)
    return [(north[t[swap_n]], north[t[1 - swap_n]], south[t[2 + swap_s]], south[t[3 - swap_s]])
            for t in rows]
