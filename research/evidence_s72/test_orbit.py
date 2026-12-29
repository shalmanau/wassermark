"""Exact checks for the optional S72 cyclic mixture. No classifier, no texts."""

from collections import Counter
from fractions import Fraction
from math import comb

import pytest

from . import orbit as o


def test_shape_and_cyclic_distances():
    expected = ((10,2,2,2), (8,6,0,2), (6,8,2,0), (2,8,6,0))
    i = 0
    for target, (count,_,_) in zip(expected,o.PATTERNS,strict=True):
        rows = o.template(i)
        assert rows == o.template(i+count-1)
        assert len(set(rows)) == 17
        for a in rows:
            assert len(a)==6 and a<=set(range(40))
            h = Counter(len(a & b) for b in rows if a!=b)
            assert max(h)<=3
            assert tuple(h[t] for t in range(4))==target
        i += count
    assert i==o.TICKETS==640
    for j in (-1,640):
        with pytest.raises(ValueError):
            o.template(j)


def test_conditional_balance_by_all_tickets_and_rows():
    # For every possible true shift, count appearances of rival shifts at
    # every intersection. Shuffling assignments then divides by 16 for
    # each individual rival.
    h = [Counter() for _ in range(o.M)]
    for ticket in range(o.TICKETS):
        rows = o.template(ticket)
        for i,a in enumerate(rows):
            h[i].update(len(a & b) for j,b in enumerate(rows) if i!=j)
    for freq in h:
        assert sum(freq.values())==16*640
        for t in range(4):
            shell = comb(6,t)*comb(34,6-t)
            assert freq[t]*o.D == o.TICKETS*16*shell


def test_counts_levels_and_interface():
    assert o.V == 3838380
    assert o.SHELL == (1344904,1669536,695640,119680)
    assert o.D == 3829760 and o.V-o.D==8620==1+6*34+comb(6,2)*comb(34,2)
    assert o.rival_bound(1)==Fraction(1,239360)
    for denominator,limit in ((100,2257),(1000,225)):
        assert o.V//(17*denominator)==limit
        assert o.rival_bound(limit)<Fraction(1,denominator)
    assert o.rival_bound(o.D)==1 and o.rival_bound(0)==0
    with pytest.raises(ValueError):
        o.rival_bound(-1)
    for seed in range(72001,72018):
        x=o.book(seed)
        assert isinstance(x,tuple) and len(x)==17 and x==o.book(seed)
        assert all(isinstance(a,frozenset) and len(a)==6 and a<=set(range(40)) for a in x)
        assert all(len(a&b)<=3 for i,a in enumerate(x) for b in x[i+1:])


def test_priority_error_after_one_release():
    t = frozenset(range(6))
    protected = {t} | {t-{old}|{new} for old in t for new in range(6,40)}
    assert len(protected)==205
    for overlap, size in enumerate((205,205,205,196,128,0,0)):
        x = frozenset(range(overlap)) | frozenset(range(6,12-overlap))
        assert len(t & x) == overlap and len(x)==6
        assert sum(len(y & x)<=3 for y in protected)==size
        assert o.rival_bound(size)==Fraction(size,239360)
