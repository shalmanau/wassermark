"""Finite witness for confusion graphs with sender-only admissible sets.

A deliberately small pedagogical codec. No detection or confidentiality.
The public read() uses only text, the modulus and the number of blocks.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby, product

from wassermark.meaning_text import Edit, END_RE, SEED, _digest, _pieces, apply, words

Key = tuple[int, ...]
Point = tuple[int, int]
KEY = SEED + b"/shannon194"
PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31)


def triangle(k: int):
    """Vertices are words over a ternary alphabet. A mask rules out one symbol per cell."""
    vs = tuple(product(range(3), repeat=k))
    edges = {
        ban: tuple(i for i, v in enumerate(vs) if all(x != b for x, b in zip(v, ban)))
        for ban in vs
    }
    return vs, edges


def color_hist(n_vertices: int, edges: tuple[Key, ...]) -> dict[int, int]:
    """Enumerate all vertex partitions up to relabelling; count valid ones by size."""
    limit = min(map(len, edges))
    hist = {k: 0 for k in range(1, limit + 1)}
    colors = [0] * n_vertices

    def go(at: int, n: int):
        if at == n_vertices:
            if all(len({colors[i] for i in e}) == n for e in edges):
                hist[n] += 1
            return
        for c in range(min(n + 1, limit)):
            colors[at] = c
            go(at + 1, max(n, c + 1))

    go(0, 0)
    return hist


def majority(series: Key):
    for x in set(series):
        if 2 * series.count(x) > len(series):
            return x
    return None


def exhaustive():
    hist = {}
    for k in (1, 2):
        vs, edges = triangle(k)
        hist[k] = color_hist(len(vs), tuple(edges.values()))
    assert max(n for n, count in hist[1].items() if count) == 1
    assert max(n for n, count in hist[2].items() if count) == 3
    # Each allowed 2 x 2 subrectangle must see three sums.
    table = {ban: {sum(vs[i]) % 3: vs[i] for i in edge} for ban, edge in edges.items()}
    assert all(len(d) == 3 for d in table.values())
    clean = noisy = 0

    def read_pairs(row: tuple[Point, ...]):
        return majority(tuple(sum(pair) % 3 for pair in row))

    for masks in product(vs, repeat=3):
        for message in range(3):
            row = tuple(table[mask][message] for mask in masks)
            assert read_pairs(row) == message
            clean += 1
            for i, original in enumerate(row):
                for v in vs:
                    if v == original:
                        continue
                    assert read_pairs(row[:i] + (v,) + row[i + 1 :]) == message
                    noisy += 1
    accepted = sum(1 for row in product(vs, repeat=3) if read_pairs(row) is not None)
    return dict(
        polychromatic_partitions=hist,
        private_masks=len(vs) ** 3,
        clean=clean,
        one_group_corruption=noisy,
        accepted_uniform_words=accepted,
        total_uniform_words=len(vs) ** 3,
    )


@lru_cache(maxsize=16384)
def edge(a: str, b: str) -> int:
    return _digest(KEY, a.encode() + bytes(1) + b.encode()) & ((1 << 64) - 1)


def links(left, seq, right):
    value = 0
    for word in (*seq, right):
        value += edge(left, word)
        left = word
    return value


def cuts(n: int, blocks: int) -> Key:
    if n < blocks or blocks <= 0:
        raise ValueError("one or more groups required per block")
    return tuple(i * n // blocks for i in range(blocks + 1))


def totals(p, blocks: int) -> Key:
    limits = cuts(p.n, blocks)
    sums = [0] * blocks
    for i, part in groupby(zip(p.groups, p.tokens), lambda row: row[0]):
        j = bisect_right(limits, i) - 1
        sums[j] += links("", tuple(w for _, w in part), "")
    return tuple(sums)


def residues(text: str, prime: int, blocks: int = 3) -> Key:
    return tuple(x % prime for x in totals(_pieces(text), blocks))


def read(text: str, prime: int = 3, blocks: int = 3):
    """A public fixed decoder. It has no reference text or private author choices."""
    try:
        return majority(residues(text, prime, blocks))
    except ValueError:
        return None


@dataclass(frozen=True)
class Option:
    lo: int
    hi: int
    delta: int
    edit: Edit


def options(p, edits, blocks=3):
    limits = cuts(p.n, blocks)
    rows = [[] for _ in range(blocks)]
    for e in edits:
        a, b = bisect_left(p.starts, e.start), bisect_left(p.ends, e.end)
        if (
            e.start < 0 or e.end <= e.start or b >= len(p.tokens) or b < a
            or p.starts[a] != e.start or p.ends[b] != e.end or p.groups[a] != p.groups[b]
            or END_RE.search(e.text) or not words(e.text)
        ):
            continue
        i = p.groups[a]
        left = p.tokens[a - 1] if a and p.groups[a - 1] == i else ""
        right = p.tokens[b + 1] if b + 1 < len(p.tokens) and p.groups[b + 1] == i else ""
        diff = links(left, words(e.text), right) - links(left, p.tokens[a : b + 1], right)
        # L words have L+1 transitions. Adjacent words of the same group
        # share a transition, adjacent words of different groups do not.
        rows[bisect_right(limits, i) - 1].append(Option(a + i, b + i + 2, diff, e))
    return rows


@dataclass(frozen=True)
class Path:
    cost: float
    edits: tuple[Edit, ...]


def layers(row, prime: int):
    """All variants for the same interval form one multiple-choice item."""
    key = lambda opt: (opt.hi, opt.lo)
    for (hi, lo), opts in groupby(sorted(row, key=key), key=key):
        by_delta = {}
        for opt in opts:
            d = opt.delta % prime
            if d and (d not in by_delta or opt.edit.cost < by_delta[d].cost):
                by_delta[d] = opt.edit
        if by_delta:
            yield lo, hi, by_delta


def solve(row, prime: int, base: int = 0):
    """Simultaneously compute exact residues, min costs and Cauchy-Davenport certificate."""
    ends = []
    capacity = [0]
    best = [{base % prime: Path(0.0, ())}]
    for lo, hi, by_delta in layers(row, prime):
        k = bisect_right(ends, lo)
        capacity.append(max(capacity[-1], capacity[k] + len(by_delta)))
        d = best[-1].copy()
        for v, path in best[k].items():
            for delta, e in by_delta.items():
                target = (v + delta) % prime
                cost = path.cost + e.cost
                if target not in d or cost < d[target].cost:
                    d[target] = Path(cost, path.edits + (e,))
        best.append(d)
        ends.append(hi)
    assert len(best[-1]) >= min(prime, 1 + capacity[-1])
    return best[-1], capacity[-1]


def witnesses(text, edits, prime: int = 3, blocks: int = 3):
    p = _pieces(text)
    paths, strengths = zip(*(solve(row, prime, base) for row, base in zip(
        options(p, edits, blocks), totals(p, blocks)
    )))
    full = all(len(x) == prime for x in paths)
    if full:
        for i in range(prime):
            out = apply(text, tuple(e for d in paths for e in d[i].edits))
            assert residues(out, prime, blocks) == (i,) * blocks
            assert read(out, prime, blocks) == i
    return paths, strengths
