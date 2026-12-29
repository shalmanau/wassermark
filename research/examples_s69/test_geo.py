from collections import Counter
from fractions import Fraction
from math import comb

import pytest

from . import typed as t
from .audit import ball
from .geo_answer import LABELS, extract, genitive, render
from .geo_audit import prices, tiny


def test_typed_orbits():
    assert tiny()==2048
    for g in (55,56,57,58,59,60):
        high=prices(g)[0]
        assert (high["left"],high["right"],high["whole"])==(3,3,1)
        assert Fraction(high["exact"])==Fraction(677*(4*g-15),g*comb(g-1,4)*6)
        assert (Fraction(high["exact"])<=Fraction(1,1000))==(g>=59)
    for k in (6,8):
        x={1,2,*range(3,k,2),*range(k+2,k*2,2)}
        # The two lists have disjoint pair indices.
        assert t.orbit(x)==t.legal(k)
        actual=Counter(t.orbit(y) for y in ball(x))
        for h,n in actual.items():
            # Reverse double counting by orbit size.
            a,b,c,d=h
            orbit_size=comb(59,b)*comb(59-b,c)*comb(59-b-c,d)
            assert t.overlap(k,h)*orbit_size==n*t.size(k)


def test_typed_names():
    for lang in LABELS:
        for i,name in LABELS[lang].items():
            assert extract(name.upper())=={i}
            if i%2==1 and lang=="ru":
                assert extract(genitive(name))=={i}
    assert extract("Украина и Киев")==extract("Ukraine, Kyiv, Kiev")
    assert extract("BRASILIA")!=extract("Brazil")
    assert extract("Brasília, Brasilia")==extract("Бразилиа")
    assert extract("Turkey Türkiye")==extract("Турции")
    assert extract("Baku Hanoi")==extract("Баку Ханоя")
    assert not extract("Открытка 123. Страна? Capital! City!")


def test_mixed_lengths_and_payloads():
    idx=t.Index()
    for k,m in t.c.SHORT.items():
        assert idx.total(k)>m
        for i in (0,m-1,idx.total(k)-1):
            values=idx.unrank(k,i)
            assert t.orbit(values)==t.legal(k)
            assert idx.rank(values)==i
    b=t.Book(idx,21)
    for raw in (None,b"\0",b"\0\0",b"hu",b"\xff\xff"):
        x=b.write(raw)
        for lang in ("ru","en"):
            words=extract(render(x,lang))
            assert words==x
            assert b.read(words).raw==raw
        for y in ball(x):
            assert b.read(y).raw==raw
    with pytest.raises(ValueError):
        b.write(b"abc")


def test_false_roles_declined():
    with pytest.raises(ValueError):
        render({1,2,3,5,7,9},"ru")
    with pytest.raises(ValueError):
        render({1,2,3,4,5,6},"en")
