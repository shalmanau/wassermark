from collections import Counter
import itertools as it
from math import comb
from random import Random

import pytest

from .channel import Evidence, LEVELS, M, N, R, RULES, base, book, neighborhoods, permute, tails, weight


def test_inclusive_rank_histograms():
    rng=Random(72)
    for n,r in ((6,3),(10,4),(12,5)):
        all_plans=[frozenset(row) for row in it.combinations(range(n),r)]
        for distinct in (1,2,4,8):
            scores=[rng.randrange(distinct) for _ in range(n)]
            f=Evidence.build(scores,r)
            assert f.volume==len(all_plans)
            for x in range(len(f.tail)):
                ranked=[w for w in all_plans if weight(w,scores)>=x]
                assert len(ranked)==f.tail[x]
                assert sum(len(f.top-w)>1 for w in ranked)==f.outside[x]
            for m,factor,method in it.product((1,2,5),(1,3,7,10,35),RULES):
                size=sum(1 for w in all_plans if (u:=f.cost(w,method)) is not None
                         and m*factor*u<=f.volume)
                assert size==f.size(m,factor,method)
                assert size*m*factor<=f.volume


def test_enumerate_small_permutations():
    # r=3, n=7 accommodates two disjoint words. At alpha=1 the reserve also
    # accepts extra candidates in addition to the 13 protected per message.
    n=7
    f=Evidence.build((0,5,4,3,3,2,1),3)
    books=[permute(p,3,2) for p in it.permutations(range(n))]
    assert len(set(Counter(w[0] for w in books).values()))==1
    for factor,method in it.product((1,2,4,10),RULES):
        count=sum(f.decode(b,factor,method) is not None for b in books)
        assert count*f.volume<=len(books)*2*f.size(2,factor,method)
        if method in ("hard","exact"):
            assert count*f.volume==len(books)*2*f.size(2,factor,method)


def test_all_local_substitutions_real_size():
    for seed in (72001,72017):
        words=book(seed)
        assert len(words)==M
        observed={}
        for i,w in enumerate(words):
            assert all(len(w-u)>=3 for u in words if u!=w)
            for v in neighborhoods(w,N):
                assert v not in observed
                observed[v]=i
        assert len(observed)==M*(1+R*(N-R))
        for v,index in observed.items():
            f=Evidence.build(tuple(int(i in v) for i in range(N)))
            for level in LEVELS:
                assert f.decode(words,level,"reserve")==index
                assert f.decode(words,level,"hard")==index
                assert f.size(M,level,"reserve")>=f.protected


def test_equal_scores_no_soft_leak():
    f=Evidence.build((0,)*N)
    assert f.volume==3838380 and f.protected==205
    assert f.top==frozenset(range(R))
    for lev in LEVELS:
        assert f.size(M,lev,"soft")==0
        assert f.size(M,lev,"reserve")==f.protected
        assert f.decode(book(15),lev,"soft") is None
    with pytest.raises(ValueError):
        Evidence.build([0,256,257],2)
    with pytest.raises(ValueError):
        permute([0,2,2],1,1)


def test_book_subsample_marginal():
    assert len(base(6,3,2))==2
    assert book(72002)[:1]==book(72002,m=1)
    assert len(set(book(72003)))==17
