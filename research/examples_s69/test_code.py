from itertools import combinations
import math

import pytest

from . import code as c
from .answer import EN, RU, GEN, extract
from .audit import ball, numeric, toy, v_kl
from .trial import cases


def test_table_orbits_and_prices():
    assert toy(5) == 5120
    data = numeric()
    for k in (6,8):
        s,d = k-2,c.G-k+1
        check = (1+s*(2*d+3)+math.comb(s,2)*(4*math.comb(d,2)+4*d+1)
                 +2*s*(d+(s-1)*(2*d+1))+d+2*s*d)
        assert v_kl(k,k)==check
        assert v_kl(k,k+2)==4*math.comb(d,2)
        assert v_kl(k,k-2)==math.comb(s,2)
    assert c.price(7,1) == (c.Fraction(5*c.SHORT[6],c.cardinality(6))
                            +c.Fraction(106*c.SHORT[8],c.cardinality(8)))
    assert max(x["probability"] for x in data["prices"].values()) < .001


def test_tiny_independent():
    for k,ell in ((3,3),(3,5),(5,5),(5,3)):
        g=5
        x=frozenset({1,2,*range(3,2*k-1,2)})
        neighbours = set(ball(x,g))
        n = 0
        for y in combinations(range(1,2*g+1),ell):
            y=frozenset(y)
            if c.shape(y)[1]==1 and neighbours.intersection(ball(y,g)):
                n += 1
        assert n==v_kl(k,ell,g)


def test_bytes_and_bounds():
    for i in range(1,9):
        for b in (bytes(i), bytes([255])*i, bytes(range(i))):
            assert c.unpack(*c.pack(b))==b
    for b in (b"", bytes(9), "hu", 0):
        with pytest.raises(ValueError):
            c.pack(b)
    assert c.unpack(*c.pack(None)) is None
    assert c.pack(b"hu")[0] == 6
    assert c.pack(b"HU")[0] == 8
    for k,n in c.MODES.items():
        with pytest.raises(ValueError):
            c.unpack(k,n)


def test_names_and_render():
    for d in (RU,EN,GEN):
        for i,name in d.items():
            assert extract("("+name.upper()+")... 34!")=={i}
    assert extract("Na Cl Y. 42 17 95 118")==set()
    index=c.Index()
    for key,i,raw,k,source,lang,text in cases(index):
        assert extract(text)==source, key
        book=c.Book(index,69000+i)
        assert book.read(source).raw==raw


def test_first_edit_without_original():
    index=c.Index()
    for n in (6,8):
        k=0
        for raw in ((None,b"aa",b"hu",b"zz") if n==6 else (b"\x00",b"\xff",b"\x00\x00",b"\xff\xff")):
            book=c.Book(index,1+k)
            k+=1
            x=book.write(raw)
            for y in ball(x):
                got=book.read(y)
                assert got is not None
                assert got.recovered==x and got.raw==raw
                assert got.price<=c.Fraction(1,1000)
    assert book.read([]) is None
    assert book.read(range(1,10)) is None
