"""Small exact-law checks for S30e, independent of the minimax enumeration."""
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from research.grammar_example import balance as b
from research.grammar_example import balance_check as check
from research.grammar_example import balance_trials as replay


@pytest.mark.parametrize("sizes",[(2,2,2,2),(3,2,2),(2,1,1,2)])
def test_conditional_balance(sizes):
    groups=tuple(i for i,d in enumerate(sizes) for _ in range(d))
    valid=tuple(i%3!=0 for i in range(len(groups)))
    picker=b.Selector(groups,valid)
    rng=np.random.default_rng(42)
    for r in range(1,len(sizes)+1):
        masses=[Fraction(0)]*len(groups)
        success=0
        for offer in check.proposals(groups,r):
            weights=picker.weights(offer)
            x=picker.choose(offer,rng=rng)
            if not any(valid[i] for i in offer):
                assert x is None and not weights
                continue
            assert x in offer and valid[x]
            success+=1
            total=sum(w for _,w in weights)
            for x,w in weights:
                masses[x]+=Fraction(w,total)
        assert masses==[Fraction(success,sum(valid)) if ok else 0 for ok in valid]
        assert b.flow(sizes,picker.v,r) is not None
    scores=tuple(i%2 if ok else None for i,ok in enumerate(valid))
    rows=replay.exact(picker,scores)
    assert rows["balanced"]["collision"]["exact"]==str(Fraction(1,sum(valid)))


def test_refusal_and_nonexistence():
    with pytest.raises(ValueError):
        b.Selector((0,0,0,1),(True,False,False,True))
    assert b.flow((3,1),(1,1),2) is None
    selector=b.Selector((0,0,1,1,2,2),(False,)*6)
    assert selector.choose((0,2,4)) is None
    assert b.flow(selector.d,selector.v,3)==()
    with pytest.raises(ValueError):
        selector.weights((0,1,2))
    with pytest.raises(ValueError):
        selector.weights((-1,2,4))


@pytest.mark.parametrize("g,d",[(3,2),(4,2),(5,3)])
def test_minimax_formula_by_direct_enumeration(g,d):
    valid={i for i in range(g*d) if (i+1)%(d+1)}
    weights={i:Fraction() for i in valid}
    success=0
    for offer in combinations(range(g*d),3):
        if len({i//d for i in offer})<3:
            continue
        overlap=valid.intersection(offer)
        if not overlap:
            continue
        success+=1
        for i in overlap:
            weights[i]+=Fraction(1,len(overlap))
    k=len(valid)
    probabilities=[w/success for w in weights.values()]
    tv=sum(abs(p-Fraction(1,k)) for p in probabilities)/2
    rel=k*sum(p*p for p in probabilities)-1
    profile=[sum(i//d==j for i in valid) for j in range(g)]
    assert check.exact_risks(profile,d)==(tv,rel)
