from itertools import product
from random import Random
from research.mixtures212.probe import Variant
from research.mixtures212.algebra import parity
from .code import reachable, read, TAGS


def test_cube():
    rng = Random(221)
    for width in [8, 9, 10, 12, 16, 18]:
        rows = [
            [
                Variant(j, rng.randrange(1 << width), 0, rng.randrange(100))
                for j in range(1 + rng.randrange(4))
            ]
            for i in range(6)
        ]
        rows[0].append(rows[0][0])
        count, back = reachable(rows, width)
        must = {parity(v.original for v in g) for g in product(*rows)}
        for tag in range(256):
            assert count(tag) == sum((k & 255) == tag for k in must)
        for k in list(must) + [rng.randrange(1 << width) for i in range(1000)]:
            found = back(k)
            assert bool(found) == (k in must)
            if found:
                assert all(a in g for a, g in zip(found, rows, strict=True))
                assert parity(v.original for v in found) == k


def test_read():
    class Reader:
        def read(self, t):
            return t

    for bits, tag in TAGS.items():
        for k in range(1 << bits):
            assert read((k << 8) | tag, Reader(), bits) == k
            assert read((k << 8) | (tag ^ 1), Reader(), bits) is None
            assert read((k << 8) | tag, Reader(), 24 - bits) is None
