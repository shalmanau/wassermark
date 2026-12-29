from fractions import Fraction
from itertools import combinations
import json
from math import comb
from pathlib import Path
import random

import numpy as np
import pytest

from . import audit
from .channel import Book, CATALOG, LEVELS, M, N, evidence, payload
from .compatibility import report
from .cyclic import CyclicIndex
from .topics import Topics, max_price


@pytest.mark.parametrize("k", LEVELS)
def test_independent_lagrange_check(k):
    """Second derivation supplied by Diffusion, using Lagrange inversion."""
    v=comb(N,k)
    d=sum(comb(k,r)*comb(N-k,r) for r in range(3,k+1))
    rows=CATALOG[str(k)]
    total=sum(row["tickets"] for row in rows)
    checks=[Fraction() for _ in range(k+1)]
    for row in rows:
        a,q=row["points"],row["mod"]
        assert row["tickets"]>0
        assert len(a)==len(set(a))==N and all(0<=x<q for x in a)
        assert len({(i+j)%q for i,j in combinations(a,2)})==780
        dp=np.zeros((k+1,q),dtype=np.int64)
        dp[0,0]=1
        for n,i in enumerate(a[::-1]):
            b=dp.copy()
            end=min(n+1,k)
            if i:
                dp[1:end+1,i:]+=b[:end,:-i]
                dp[1:end+1,:i]+=b[:end,-i:]
            else:
                dp[1:end+1]+=b[:end]
        # Include identical pairs. A(t)=(1+t)^40*D(t/(1+t)^2).
        assert all(comb(N,r)==int(dp[r].sum()) for r in range(k+1))
        assert int(dp[k].min())==row["minimum"]>=M
        powers=[int(line@line) for line in dp]
        assert powers[-1]-v==row["C"]
        for u in range(1,k+1):
            pairs=comb(N,u)*comb(N-u,u)
            x=sum(((-1)**(u-i))*powers[i] * (
                  i*comb(39-u-i,u-i) + (40*comb(39-u-i,u-i-1) if i<u else 0))
                  for i in range(u+1))
            assert x==u*(row["d"][u-3] if u>=3 else 0)
            checks[u]+=Fraction(row["tickets"]*x*v*d,row["C"]*u*total*pairs)
        # Compare all implemented color counts and a rank in each design.
        idx=CyclicIndex(k,row)
        assert np.array_equal(idx.counts,dp[k])
        for target in (0,q-1):
            for rank in (0,M-1,int(dp[k,target])-1):
                ids=idx.unrank(rank,target)
                assert idx.rank(ids,target)==rank
    assert all(t==1 for t in checks[3:])


def test_all_ties_and_small_instances():
    assert audit.small()>500
    assert report()==json.loads(Path(__file__).with_name("compatibility.json").read_text())
    for k in LEVELS:
        t,extra,popped=evidence([0]*N,k,628)
        assert t==frozenset(range(k))
        assert extra==() and 628-k*(N-k)<=popped<=629


@pytest.mark.parametrize("k", LEVELS)
def test_correction_includes_mark_and_zero(k):
    b=Book(258,k)
    assert audit.neighborhood(b)==4*(1+k*(N-k))
    for raw in (None,b"\0\0",b"hu",b"\xff\xff"):
        ids=b.write(raw)
        s=[int(i in ids) for i in range(N)]
        assert b.read(s).result.raw==raw
        # The moderate synthetic loss in audit.py allows both decoders.
        # If the lost fact receives an arbitrarily low score, sums can fail.
        s[min(ids)]=-1000
        assert b.read(s).result.raw==raw
        assert b.read(s,protected=False).result is None
        assert b.read(s,reserve_cap=0).extra_count==0


@pytest.mark.parametrize("k,f",[(11,1),(15,1),(15,2),(15,3)])
def test_forbidden_pairs(k,f):
    edges=[(2*i,2*i+1) for i in range(f)]
    b=Book(72999,k,mode="compatible",forbidden=edges)
    assert audit.neighborhood(b)==4*(1+k*(N-k))
    c=json.loads(Path(__file__).with_name("compatibility.json").read_text())
    a=c["levels"][str(k)]["excluded"][f-1]
    assert b.index.total==a["legal"] and b.index.counts.min()>=a["color_floor"]
    for raw in (None,b"\0\0",b"\xff\xff",b"hu"):
        out=b.write(raw)
        assert not any(set(edge)<=out for edge in edges)
        assert b.read([int(i in out) for i in range(N)],
                      reserve_cap=a["sufficient_extra"]).result.raw==raw


@pytest.mark.parametrize("k", LEVELS)
def test_all_topics(k):
    b=Topics(72747,k)
    assert max_price(k)<=LEVELS[k]
    rng=random.Random(1376)
    for m in [0,1,65536,*rng.sample(range(M),32)]:
        raw=payload(m)
        x=b.write(raw)
        assert len({i//10 for i in x})==4
        assert b.read_top(x).raw==raw
        for i in x:
            other=min(set(range(N))-x)
            assert b.read_top((x-{i})|{other}).raw==raw


def test_rejections():
    with pytest.raises(ValueError):
        Book(0,11,mode="compatible",forbidden=((1,2),(2,3)))
    with pytest.raises(ValueError):
        Book(0,11,mode="compatible",forbidden=((1,2),(3,4)))
    with pytest.raises(ValueError):
        Book(0,15,forbidden=((1,2),))
    b=Book(0,11,mode="field")
    with pytest.raises(ValueError):
        b.write(b"\0")
    with pytest.raises(ValueError):
        b.read([1]*40,alpha=.001)
    with pytest.raises(ValueError):
        b.read([1]*39)

