from fractions import Fraction
from itertools import combinations, permutations
import pytest
from .exposure import exposure


def test_all_orders():
    for trig, target in [((1,5),(2,3,7)),((3,4,5),(1,2,7)),((1,2,5),(3,4,6,7)),((1,2,3),()),((),(7,))]:
        for k in range(2,8):
            for flag,build in [(True,combinations),(False,permutations)]:
                complete = list(build(range(1,8),k))
                hit = sum(any(i in trig and j in target for i,j in zip(case,case[1:])) for case in complete)
                assert exposure(7,k,trig,target,sorted_order=flag) == Fraction(hit,len(complete))


def test_reject_overlap():
    with pytest.raises(ValueError):
        exposure(6,4,(1,3),(3,4),sorted_order=True)
