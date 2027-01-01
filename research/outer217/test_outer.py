from itertools import product
from random import Random

from research.mixtures212.algebra import span
from .outer import decode, LABELS, ERRORS, SHIFT, MASK, Q, K, admissible


def test_all_replacements_and_guard_widths():
    assert len(ERRORS) == 1 + Q * (Q - 1) // 2
    assert len(span(LABELS)) == 30
    for old, new in product(LABELS, repeat=2):
        change = old ^ new
        assert admissible(change) and ERRORS[change & MASK] == change
        for guard in (0, 8):
            for m in (0, 1, 128, 255):
                raw = (m << (2 * K + guard)) ^ SHIFT ^ change
                assert decode(raw, guard=guard) == m


def test_unimpaired_values_unknown_only_above_budget():
    rnd = Random(217)
    for i in range(50):
        high = rnd.getrandbits(20)
        payload = rnd.randrange(256)
        raw = (high << 26) ^ (payload << 18) ^ SHIFT
        assert decode(raw, guard=8) == payload
        for j in range(8):
            assert decode(raw ^ (1 << (10 + j)), guard=8) is None
