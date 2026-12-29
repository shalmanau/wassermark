"""Independent finite-sample checks of the conditional S31-F3 law."""
from fractions import Fraction
from itertools import combinations, permutations
from math import comb

import pytest

from research.geo_fuzzy import active as a
from wassermark import cities as c,geo_fuzzy as f


def test_free_histograms_and_thresholds():
    north=[0,5,0,6,8]
    south=[3,0,3,6]
    n,s=map(len,(north,south))
    left,right=([x for x in group if x] for group in (north,south))
    tails=f.score_tail(n,s,left,right)
    for k in (3,4):
        for t in range(32):
            all_pairs=[p+q for p in combinations(north,2) for q in combinations(south,2)]
            good=sum(sum(v>0 for v in row)>=k and sum(row)>=t for row in all_pairs)
            assert a.prob(n,s,left,right,k,t)==Fraction(good,len(all_pairs))
            if k==3:
                assert good==(tails[t] if t<len(tails) else 0)


def test_all_fixed_image_competitors():
    # Fix four true values, then enumerate the entire remaining product of
    # permutation groups. The five competing slots include each overlap type.
    north=[4,0,6,7,0]
    south=[0,2,5,0]
    known=[7,0,0,8]
    samples=list((p,q) for p in permutations(north) for q in permutations(south))
    for shared in (None,0,1,2,3):
        fixed=[] if shared is None else [known[shared]]
        n,s=2-(shared in (0,1)),2-(shared in (2,3))
        for k,t in ((3,10),(3,18),(4,6),(4,23)):
            values=[[*fixed,*p[:n],*q[:s]] for p,q in samples]
            good=sum(sum(v>0 for v in z)>=k and sum(z)>=t for z in values)
            expected=Fraction(good,len(samples))
            got=a.prob(5,4,[4,6,7],[2,5],k,t,shared=shared,known=sum(fixed))
            assert got==expected


@pytest.mark.parametrize("mode,d",[(1,7),(2,178)])
def test_wrong_number_can_exceed_unmarked_threshold(mode,d):
    row=a.counterexample(mode)
    assert row["neighbors"]==d
    assert row["nominal"]<.001<row["conditional"]["p"]<.01
    s=c.TABLES[mode][1]
    assert row["conditional"]["p"]==3*d/comb(s-2,2)


def test_true_pass_rules_out_a_wrong_number_across_modes():
    ids=[0,1,48,49]
    first=a.Test(0,dict.fromkeys(ids,27),3,80)
    second=a.Test(1,dict.fromkeys((72,73,532,533),27),3,80)
    assert a.risk([first,second],0,0,ids)==(True,Fraction(0))
    assert a.risk([second],0,0,ids)==(False,Fraction(256*(2*460+2*140-7),comb(460,2)*comb(140,2)))
