from itertools import product
from random import Random
import pytest
from .algebra import extend, span, spaces, parity, success
from .probe import Variant, write


def test_spaces():
    rng = Random(212000)
    for _ in range(120):
        rows = [
            [rng.randrange(16) for child in range(rng.randint(1, 3))]
            for j in range(rng.randint(1, 6))
        ]
        all_sets = {span(order) for order in product(*rows)}
        mins = {
            a
            for a in all_sets
            if not any(
                other != a and all(extend(a, x) == a for x in other)
                for other in all_sets
            )
        }
        for k in range(5):
            assert set(spaces(rows, k)) == {a for a in mins if len(a) <= k}


def test_spectrum():
    rng = Random(9)
    for n in range(10):
        for _ in range(20):
            d = [rng.randrange(32) for i in range(n)]
            probs = (0, 0.05, 0.5, 0.92, 1)
            counts = success(d, probs)
            good = [
                mask.bit_count()
                for mask in range(1 << n)
                if not parity(x for i, x in enumerate(d) if mask >> i & 1)
            ]
            for p in probs:
                assert counts[f"{p:g}"] == pytest.approx(
                    sum(p**k * (1 - p) ** (n - k) for k in good)
                )
            assert counts["0.5"] == 2 ** -len(span(d))


def test_two_clean_endpoints_insufficient():
    assert success([1, 1, 2, 2, 4, 4, 8, 8])["1"] == 1
    assert success([1, 1, 2, 2, 4, 4, 8, 8])["0.5"] == 1 / 16


def test_forced_change_if_original_disallowed():
    rows = [
        [Variant(0, 0, 2, 0), Variant(1, 1, 0, 1)],
        [Variant(0, 0, 0, 0), Variant(1, 2, 3, 1)],
    ]
    assert write(rows, 3, 2, False)
    assert write(rows, 3, 2, True) is None
    assert write(rows, 1, 2, True, ()) == [rows[0][1], rows[1][0]]
