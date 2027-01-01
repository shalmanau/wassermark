from itertools import product
from random import Random

from wassermark.meaning_ladder import (
    BITS,
    CHECK,
    COLUMNS,
    GUARD,
    SIZE,
    correct,
    project,
)


def test_disjoint_error_classes():
    rng = Random(205)
    assert len({v % (1 << GUARD) for v in COLUMNS}) == SIZE
    for x, y in product(range(SIZE), repeat=2):
        depth = len({x, y} - {0}) if x != y else 0
        data = rng.getrandbits(90)
        v = data << (GUARD + CHECK)
        v |= rng.getrandbits(CHECK - BITS * depth) << (GUARD + BITS * depth)
        assert project(v, depth) == data << (GUARD + BITS * depth)
        read = correct(v ^ COLUMNS[x] ^ COLUMNS[y])
        assert read and read.data == data and read.changed == depth


def test_count_accepted_guards_by_syndrome():
    # For each possible BCH syndrome: always zero, possibly one valid
    # odd marker, possibly one valid nonzero even marker.
    from wassermark.meaning_ladder import DOUBLES

    assert len(DOUBLES) == 127 * 126 // 2
    assert all(v & 1 for v in COLUMNS[1:])
    assert all(v % (1 << GUARD) and not v & 1 for v in DOUBLES.values())
    for z in range(1 << CHECK):
        low = z << GUARD
        assert correct(low).changed == 0
        if z % SIZE:
            assert correct(low | (COLUMNS[z % SIZE] % (1 << GUARD))).changed == 1
        if z in DOUBLES:
            assert correct(low | (DOUBLES[z] % (1 << GUARD))).changed == 2
