"""Checks of the separate span bound and finite triple-error construction."""

from fractions import Fraction
from itertools import combinations
from random import Random

from wassermark.meaning_ladder import Reading

from .codec import S205
from .span import coverage
from .triple import ACCEPTANCE, T, read_value, triples


def test_span_count_against_brute_force():
    rng = Random(213)
    for check in range(1, 7):
        for k in range(12):
            start = rng.getrandbits(check + 16)
            steps = [rng.getrandbits(check + 16) for _ in range(k)]
            reachable = {start}
            for step in steps:
                reachable |= {v ^ step for v in reachable}
            valid = {v >> check for v in reachable if not v & ((1 << check) - 1)}
            assert len(valid) == coverage(start, steps, check)
    assert coverage(0, [1 << i for i in range(33)], 17) == 65536
    assert coverage(1, [1 << i for i in range(1, 33)], 17) == 0


def test_all_triples_and_lower_classes():
    assert ACCEPTANCE == Fraction(80291, 33554432) < S205.acceptance
    assert len(triples()) == 39711
    data = 0xD16C
    centre = data << T.checks
    for changes in range(4):
        for colours in combinations(range(1, T.q), changes):
            v = centre
            for x in colours:
                v ^= T.columns[x]
            assert read_value(v) == Reading(data, changes)
            for suffix in (1, 2, 3):
                result = read_value(v ^ (suffix << (T.checks + 16)))
                assert result == (None if changes == 3 else Reading(data, changes))


def test_unconstrained_middle_field_at_first_level():
    for b in range(1 << T.b):
        for x in range(T.q):
            v = (0x1234 << T.checks) | (b << (T.guard + T.a))
            assert read_value(v ^ T.columns[x]) == Reading(0x1234, int(x != 0))


def test_colour_count_with_the_same_ideal_acceptance_budget():
    from math import comb

    cap = int(S205.acceptance * (1 << 22))
    assert cap == 10160
    for q, h9s, h10 in ((64, 10145, 10081), (65, 10336, 10272)):
        assert q * 128 + comb(q - 1, 2) == h9s
        assert (2 * q - 1) * 64 + comb(q - 1, 2) == h10
        assert (h9s <= cap) == (h10 <= cap) == (q == 64)
    assert 128 * 32 + comb(127, 2) == 12097 > cap


def test_triple_address_count_at_fixed_lower_widths():
    from math import comb

    def addresses(q, k):
        return q * 2 ** (k - 16) + comb(q - 1, 2) * 2 ** (k - 23) + comb(q - 1, 3)

    assert addresses(64, 24) == 60001 > S205.acceptance * 2**24 == 40641
    assert addresses(64, 25) == 80291 == ACCEPTANCE * 2**25
    assert 80291 < S205.acceptance * 2**25 == 81282 < addresses(65, 25) == 83008
