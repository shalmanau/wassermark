"""The S29 detector protects freely chosen examples with known hemispheres."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import nextafter,inf
import pytest
from wassermark import cities as c
from research.geo_review.count import charges


def test_costs():
    for mode,(n,s,m,p) in enumerate(c.TABLES):
        for shape,cost in charges(n,s).items():
            assert c.price(mode,*shape)==nextafter(float(cost*m),inf)<.001
        assert c.price(mode,4,0)==0.
        assert c.price(mode,1,1)==0.
        assert c.price(mode,2,4)==0.


def test_keys_and_failure_cases():
    with pytest.raises(ValueError):
        c.CityKey(tuple(range(12)))
    r=c.CityReader(c.CityKey.fresh())
    for bad in ((0,0),(1,None),(16,True),(8,-1),(8,256),(32,123),(16,None)):
        with pytest.raises(ValueError):
            r.encode(*bad)
    with pytest.raises(ValueError):
        r.read([1,c.COUNT])
    assert not r.detect("Cities near the equator.").detected
    first=r.encode()
    second=r.encode(8,1)
    assert not r.read(first[:3]+second[:3]).detected
    assert not r.read(first[:2]).detected
    assert not r.read(first,alpha=.00001).detected
    assert not r.read(first+second).detected
    assert r.read(first+second[:1]).detected


def test_domain_and_aliases():
    data,lookup=c.vocabulary()
    for i,rec in enumerate(data):
        assert all(c.extract(form)=={i} for form in (*rec['names'],*rec['alt']))
    assert len(lookup)>3*len(data)
    for mode in range(3):
        for word in (0,c.TABLES[mode][2]-1):
            r=c.CityReader(c.CityKey.demo(634001))
            msg=word if mode else None
            places=r.encode(8*mode,msg)
            for lang in c.LANGS:
                t=r.write(8*mode,msg,lang=lang)
                assert c.extract(t)==set(places)
                hit=r.detect(t)
                assert (hit.detected,hit.bits,hit.value)==(True,8*mode,msg)
                assert r.detect(t.upper())==hit
            for i in range(4):
                intact=places[:i]+places[i+1:]
                for adding in ((),(places[(i+1)%4],),(126,),(c.COUNT-1,)):
                    hit=r.read(intact+adding)
                    assert (hit.detected,hit.bits,hit.value)==(True,8*mode,msg)


def test_inverse_pairs():
    for m,(n,s,M,p) in enumerate(c.TABLES):
        for x in range(0,M,1 if m<2 else 97):
            z=c.positions(m,x)
            for a,b in combinations(z,2):
                assert c.inverse_pair(m,a,b)==c.inverse_pair(m,b,a)==x
