"""S40b. Conditional wrong-number bounds for the old priority after one release."""
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb, perm, prod
import json

import numpy as np

from wassermark import entities as ep, event_code as ec, event_extra as lex, entity_rs
from wassermark.event_reader import EventCosts
from wassermark.exercise_reader import CompleteExerciseReader as Old, ExerciseKey
from .reader import OverflowReader, agreement_counts
from .plus import incompatible
from .attain import sharp as conditional_max
from .study import HERE


CANONICAL = (1,1,2)
PARTIAL = (3,7,32)
ORIGINAL = ((160,160,160),(161,161,161))


def direct_tail(sizes, t):
    """Polynomial dynamic program with integer coefficients."""
    counts = [1]
    for s in sizes:
        a = [comb(ep.Q-s,2),s*(ep.Q-s),comb(s,2)]
        counts = [sum(a[i]*counts[j-i] for i in range(3) if 0 <= j-i < len(counts))
                  for j in range(len(counts)+2)]
    return sum(counts[t:])


def maximum_four():
    chosen = []
    for shape in combinations_with_replacement(range(5), 3):
        for t in (4, 5, 6):
            h = direct_tail(shape,t)
            assert h == ep.tail_count(shape,t)
            if 0 < 1000*h*ep.L <= ep.C**3:
                chosen.append((h, shape, t))
    assert max(chosen) == (25281, CANONICAL, 4)
    num = max(chosen)[0]
    return Fraction((ep.L-1)*num, ep.C**3)


def public_input(language, sizes):
    if sizes == CANONICAL:
        extra = ((0,0,0),(162,162,1))
        expected, t = ORIGINAL+extra, 4
        text = lex.render(expected,language)
    elif sizes == PARTIAL:
        extra = ((0,0,0),(1,1,1))
        expected, t = ORIGINAL+extra+((2,None,None),), 6
        words = tuple(v[i][language] for v,m in zip(lex.vocabulary(),sizes,strict=True)
                      for i in range(2,m))
        text = lex.render(ORIGINAL+extra,language) + " " + " ".join(words) + "."
    else:
        raise ValueError("Check only the two predeclared inputs")
    assert lex.extract(text) == expected
    assert ep.extract(text) == tuple(frozenset(range(m)) for m in sizes)
    r,s,f = ec.shape(expected)
    assert f == 4 and not incompatible(2,r,s)
    # This call checks the public route and threshold. The seed does not
    # condition a demonstration key on being the sender of a particular slot.
    observed = Old.evaluate(OverflowReader(None,ExerciseKey.demo(637511)),text)
    assert isinstance(observed.costs,EventCosts)
    assert observed.costs.entities == ep.bound(sizes,t)
    return dict(shape=[r,s,f], entity_sizes=sizes, t=t, old_cost=observed.costs.total)


def pair_counts():
    """Mask frequencies among ordered pairs of distinct S17 slots."""
    p = entity_rs._FIELD
    assert p == 79 and ep.L == entity_rs.SLOTS
    def raw(bins):
        k, d = divmod(ep.L,bins)
        return bins*k*(k-1)+2*d*k
    h2 = raw(p*p)
    h1 = raw(p)-5*h2
    h0 = ep.L*(ep.L-1)-6*h1-15*h2
    by_size = (h0,h1,h2,0,0,0,0)
    proposed = tuple(by_size[m.bit_count()] for m in range(64))
    values = np.asarray([entity_rs._digits(i) for i in range(ep.L)],dtype=np.int64)
    a,b,c = values.T
    calculated = agreement_counts([(a+t*(b+t*c)) % p for t in range(6)],p)
    assert proposed == calculated and sum(proposed) == ep.L*(ep.L-1)
    return proposed


def overlap_chance(mask, sizes):
    out = Fraction(1)
    for i, size in enumerate(sizes):
        total = 4-((mask>>i)&1)-((mask>>(i+3))&1)
        out *= Fraction(perm(size,total),perm(ep.Q,total))
    return out


def bounds():
    sizes = PARTIAL
    h = prod(comb(n,2) for n in sizes)
    assert h == direct_tail(sizes,6) == 31248
    per_slot = Fraction(h,ep.C**3)
    counts = pair_counts()
    moment = sum(k*overlap_chance(mask,sizes) for mask,k in enumerate(counts) if k)
    high = per_slot*(ep.L-1)
    low = high-moment
    assert low >= Fraction(99,100)*per_slot*ep.L
    return dict(mask_counts=[counts[m] for m in (0,1,3)], second_factorial=str(moment),
                factorial_value=float(moment), low=str(low), high=str(high),
                low_p=float(low), high_p=float(high), fraction_of_old_ceiling=float(low/(ep.L*per_slot)))


def simultaneous():
    """S40 refuses exactly on competing pairs or S17 disagreement."""
    actual = ((0,160,160),(161,161,161))
    additions = ((0,0,0),(161,162,1))
    for lang in ("ru","en"):
        text = lex.render(actual+additions,lang)
        assert lex.extract(text) == actual+additions
        assert ep.extract(text) == tuple(frozenset(range(m)) for m in CANONICAL)
        old = Old.evaluate(OverflowReader(None,ExerciseKey.demo(637511)),text)
        assert isinstance(old.costs,EventCosts)
        assert old.costs.entities == ep.bound(CANONICAL,4)
    for role, col in enumerate(zip(*(actual+additions), strict=True)):
        if role == 0:
            assert col[:2] == col[2:]
        else:
            assert len(set(col)) == 4
    top = conditional_max(2)
    assert top["shared"] == [2,0,0] and top["slot"] == ec.number(b"\xff\xff")
    paired = Fraction(top["exact"])
    reject = paired + (1-paired)*maximum_four()
    return dict(paired=str(paired), abstain=str(reject), abstain_value=float(reject))


def analyze():
    profile = {lang: [public_input(lang,sizes) for sizes in (CANONICAL,PARTIAL)]
               for lang in ("ru","en")}
    exact = maximum_four()
    return dict(canonical=dict(exact=str(exact),p=float(exact)), partial=bounds(),
                public_inputs=profile, simultaneous=simultaneous())


if __name__ == "__main__":
    result = analyze()
    (HERE/"sharp.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)
