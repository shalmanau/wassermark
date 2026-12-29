from fractions import Fraction
import random

import pytest

from . import code as c
from . import tasks as t
from .trial import LANGS, LEVELS, THEMES, distance
from .verify import independent


def test_dynamic_program_and_minimum():
    sizes = c.counts()
    assert sizes == independent()
    assert sum(sizes) == 4**16
    assert min(sizes) == 4191716 and max(sizes) == 4197052
    assert min(sizes)**3 > c.M
    assert c.M == (2**72-1)//255
    assert c.PRICE <= Fraction(1, 1000)
    assert c.M*46**3*1000 > 4**45
    for label, count in enumerate(sizes):
        for r in (0, count//2, count-1):
            t0 = c.unrank(r, label)
            assert c.rank(t0, label) == r
            assert c._digest(t0) == label


def edits(seq):
    yield seq
    for i, x in enumerate(seq):
        yield seq[:i]+seq[i+1:]
        for y in range(4):
            if y != x:
                yield seq[:i]+(y,)+seq[i+1:]
    for i in range(len(seq)+1):
        for y in range(4):
            yield seq[:i]+(y,)+seq[i:]


def test_all_edit_types_at_each_position():
    samples = [(0,)*16, tuple([0, 3]*8), tuple([3, 2, 1, 0]*4)]
    for seed in range(3):
        samples.extend(c.Book.demo(seed).write(b"\0a\0"))
    for seq in samples:
        h = c._digest(seq)
        for word in edits(seq):
            assert c.repair(word, h) == seq
    with pytest.raises(c.Refusal):
        c.repair((0,)*14, 0)
    with pytest.raises(c.Refusal):
        c.repair((0,)*18, 0)
    with pytest.raises(c.Refusal):
        c.repair((0,)*13+(8,)*3, 0)


def test_combined_streams():
    rng = random.Random(64100)
    for n in range(100):
        b = c.Book.demo(n)
        x = rng.randbytes(8)
        seq = b.write(x)
        corrupted = tuple(rng.choice(tuple(edits(row))) for row in seq)
        assert b.read(corrupted) == x
        assert c.price(corrupted) <= c.PRICE
        assert c.price(seq) == c.PRICE
    assert c.price(((1,)*17,)*3) == Fraction(c.M, 4**48)
    alt = (tuple(i % 2 for i in range(17)),)*3
    assert c.price(alt) == Fraction(c.M*17**3, 4**48)
    assert c.price(((0,)*18,)*3) == 0


def test_bytes_and_edge_cases():
    b = c.Book.demo(2039)
    assert c.payload(0) is None
    assert c.payload(c.M-1) == b"\xff"*8
    for n in range(1, 9):
        for raw in (bytes(n), b"\xff"*n, bytes(range(n))):
            assert c.payload(c.message(raw)) == raw
            assert b.read(b.write(raw)) == raw
    for x in (b"", bytes(9), "Hu", 0):
        with pytest.raises(c.Refusal):
            b.write(x)
    for x in (-1, c.M):
        with pytest.raises(c.Refusal):
            c.payload(x)
    with pytest.raises(c.Refusal):
        b.read(((), ()))
    with pytest.raises(c.Refusal):
        c.Book((0, 1, 2), -1)


def test_cross_theme_reading():
    for k, raw in enumerate(LEVELS):
        b = c.Book.demo(64001+k)
        for theme in THEMES:
            for lang in LANGS:
                text = t.issue(b, raw, theme, lang)
                assert t.extract(text) == b.write(raw)
                assert b.read(t.extract(text)) == raw
                plain = " ".join(x.group() for x in t.TOKEN.finditer(text)).upper().replace("Ё", "Е")
                assert b.read(t.extract(plain)) == raw
                hit = next(h for h in t.find(text) if h.role == 1)
                cross = t.extract(text[:hit.start]+"five"+text[hit.end:])
                assert [len(r) for r in cross] == [17, 15, 16]
                assert b.read(cross) == raw
                assert [distance(x,y) for x,y in zip(cross,b.write(raw))] == [1,1,0]


def test_lexicon_and_ambiguous_language():
    assert t.extract("пятью жёлтыми звёздами Two northward blue") == ((3, 0), (3, 2), (3, 0))
    assert t.extract("two red circles 3 green squares 4 blue triangles five yellow stars") == (
        tuple(range(4)),)*3
    assert t.extract("два красных круга, три зелёных квадрата, четыре синих треугольника, пять жёлтых звёзд") == (
        tuple(range(4)),)*3
    assert t.extract("ДВУХ КРАСНЫХ КРУГОВ трём зелёным квадратам ЧЕТЫРЬМЯ синими треугольниками 5 желтых звезд") == (
        tuple(range(4)),)*3
    assert t.extract("северо-восток зеленоватый threefold") == ((), (), ())


def test_solution():
    seq = ((0,)*16, (1,)*16, (0,)*16)
    assert t.answer(seq, "tiles") == {"counts":[32,0,0,0], "winners":[0]}
    assert t.answer(seq, "trail") == {"east":0, "north":32, "shortest":32}
    seq = seq[:2]+(tuple([0,1,2,3]*4),)
    assert t.answer(seq, "tiles") == {"counts":[8,8,8,8], "winners":[0,1,2,3]}
    assert t.answer(seq, "trail")["shortest"] == 0
