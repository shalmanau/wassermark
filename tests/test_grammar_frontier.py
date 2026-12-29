"""Small brute-force checks independent of histogram compression."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from statistics import mean

import pytest

from research.grammar_example.frontier import Book,optimize


def verify_small(book,s):
    active=tuple(i for i,v in enumerate(s) if v is not None)
    if book.free:
        offers=Counter({active:1})
    else:
        offers=Counter()
        for row in combinations(range(len(s)),book.r):
            if len({book.groups[i] for i in row})==book.r:
                picked=tuple(i for i in row if i in active)
                if picked:
                    offers[picked]+=1
    assert book.a==sum(offers.values())
    for lam in (F(),F(1,159),F(1,12),F(2),F(13)):
        p=book.project(lam)
        assert sum(p.masses)==1 and min(p.masses)>=0
        assert all(not p.masses[i] for i in range(len(s)) if i not in active)
        q=[c-lam*v for c,v in zip(p.masses,book.s,strict=True)]
        assert p.collision-lam*p.merit==sum(
            amount*min(q[i] for i in row) for row,amount in offers.items())/book.a
        for n in range(1,len(active)+1):
            for subset in combinations(active,n):
                cap=sum(k for t,k in offers.items() if not set(t).isdisjoint(subset))
                assert sum(p.masses[i] for i in subset)<=F(cap,book.a)


@pytest.mark.parametrize("r",(1,2,3))
@pytest.mark.parametrize("free",(False,True))
def test_projection_and_duality(r,free):
    groups=(0,0,0,1,1,2,3)
    for s in ([4,3,-2,None,0,1,-1],[0,0,None,1,5,7,5],[None]*6+[1]):
        verify_small(Book(groups,s,r,free=free),s)


def test_same_slope_and_individual_targets():
    books=[Book((0,1,2,0,1,2),(4,2,-1,0,1,3)),
           Book((0,1,2,0,1,2),(3,3,7,1,None,None))]
    high=mean(b.project(F(2)).merit for b in books)
    low=mean(b.project(F()).merit for b in books)
    middle=optimize(books,(low+high)/2)
    assert middle.lam>0 and middle.merit==middle.target
    assert optimize(books,low-1).lam==0
    assert optimize(books,high).merit==high
    with pytest.raises(ValueError):
        optimize(books,high+1)
    with pytest.raises(ValueError):
        Book((0,1,2),(None,None,None))
