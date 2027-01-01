"""The two exact methods must agree on projection and grouping."""

from random import Random

from .all_messages import exhaustive, masks, translate
from .exact import count


def test_index_permutation_by_xor():
    for d in range(7):
        for a in range(1 << d):
            for b in range(1 << d):
                assert translate(1 << a, b, masks(d)) == 1 << (a ^ b)


def test_packed_vs_list_methods():
    rng = Random(213)
    for i in range(80):
        width = 16 + i % 8
        start = rng.getrandbits(width)
        msg = rng.getrandbits(16)
        rows = [
            [0] + [rng.getrandbits(width) for _ in range(rng.randint(1, 4))]
            for _ in range(rng.randrange(9))
        ]
        rows += [[0, 1 << j] for j in range(0, 16, 2)]
        exact = count(start, rows, msg)
        result = exhaustive(start, rows, msg, width)
        assert result == (exact["messages"], exact["reachable"], "bits")
    assert exhaustive(0, [], 0) == (1, True, "join")
    assert exhaustive(0, [[0, 1 << k] for k in range(33)], 53) == (65536, True, "bits")
