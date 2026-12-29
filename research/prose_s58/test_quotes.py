from itertools import combinations
from math import comb

import pytest

from . import quotes as q
from .question import payload as old_payload


def _base():
    return " ".join("Слово" + chr(1072+i//32)+chr(1072+i%32) for i in range(90)) + "."


def test_rank():
    for k in range(4, 17):
        found = set()
        for ids in combinations(range(k), 4):
            sites = tuple(i+3*j for j, i in enumerate(ids))
            r = q._rank(sites)
            assert q._unrank(r, k) == sites
            found.add(r)
        assert found == set(range(comb(k, 4)))


def test_packing():
    assert len(q.FRAMES) == 82
    for a, b in combinations(q.FRAMES, 2):
        if len(a.pattern) == len(b.pattern):
            assert sum(x is not None and y is not None and x != y
                       for x, y in zip(a.pattern, b.pattern)) >= 3
    for m in range(-257, 65536):
        assert q.message(old_payload(m)) == m
        assert q.payload(m) == old_payload(m)
    for n in range(22, q.MAX_WORDS+1):
        for level in (.001, .01):
            cap = q.capacity(n, level)
            assert 0 <= cap.bound <= level
            assert cap.low*q.STEP + cap.full*q.EXTRA <= cap.g
            for r in (0, 3, cap.q-1, cap.g-1, cap.g//2):
                roles, f, _ = cap.sites(r)
                assert cap.rank(roles, f) == r


def test_every_position():
    source = _base()
    writer = q.Writer(source)
    for raw in (None, b"\0", b"hu", b"az", b"\xff", b"\0\0", b"\xff\xff"):
        text = writer.encode(raw, 15152)
        assert q.read(text, 15152) == raw
    for m in (0, 675, -257, -1, 676, 65535):
        for u in writer.cap.labels(m):
            assert writer.cap.index(u) == m
    text = writer.encode(b"hu", q.DOMAIN-1)
    assert q.read(text.replace("«", "").replace("»", "").replace("—", ""), q.DOMAIN-1) == b"hu"
    for token in q.TOKEN.finditer(text):
        for fresh in ("Напев", "Словоаа"):
            edited = text[:token.start()] + fresh + text[token.end():]
            assert q.read(edited, q.DOMAIN-1) == b"hu"
    with pytest.raises(q.Refusal):
        q.read(text, 300000)
    with pytest.raises(q.Refusal):
        q.Writer("Иван любит музыку.").encode(None, 0)
    with pytest.raises(q.Refusal):
        q.Writer(("Рыжая собака увидела птицу. "*30).strip()).encode(b"az", 57)


def test_signatures():
    writer = q.Writer(_base())
    positions = (6, 39, 18, 60)
    for i, f in enumerate(q.FRAMES):
        text = writer.render(positions, i)
        for word in q.TOKEN.finditer(text):
            edited = text[:word.start()] + "текст" + text[word.end():]
            assert q.signature(edited)[0] == i
        assert q._positions(q.words(writer.source), q.signature(text)[1]) == positions
