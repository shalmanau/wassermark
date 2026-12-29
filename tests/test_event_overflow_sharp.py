"""S40b. Check the two conditional quantities and both public formats."""
from fractions import Fraction
from itertools import permutations

from research.event_overflow import sharp as s


def test_all_forms_and_interval():
    result = s.analyze()
    assert Fraction(result["canonical"]["exact"]) == Fraction(257,318000)
    assert Fraction(result["simultaneous"]["abstain"]) == Fraction(297803843177,368473468800000)
    low = Fraction(result["partial"]["low"])
    high = Fraction(result["partial"]["high"])
    assert low < high < Fraction(1,1000)
    assert low > Fraction(9991,10000) * Fraction(s.ep.L*31248,s.ep.C**3)
    assert result["public_inputs"]["ru"] == result["public_inputs"]["en"]


def test_bound_invariant_to_role_order():
    counts = s.pair_counts()
    for profile in set(permutations(s.PARTIAL)):
        total = sum(k*s.overlap_chance(mask,profile) for mask,k in enumerate(counts) if k)
        assert total == Fraction(991262941179,1157945612407518080)
