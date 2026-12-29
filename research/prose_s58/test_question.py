from fractions import Fraction
from math import comb

import pytest

from .question import (Book, DOMAIN, FRAMES, Refusal, letters, message, payload,
                       prepare, price, read, words)


STORY = ("Она училась в художественной школе, потом работала на выставке и сохраняла "
         "иллюстрации для городской библиотеки. Позже она возглавила мастерскую и открыла "
         "училище. Её интересовала музыка, она рисовала карандашом, затем красками "
         "и разрабатывала проекты керамики и декора.")
LONG = STORY + " " + " ".join(
    "Затем открылась " + noun + "." for noun in
    "галерея фабрика типография теплица столовая лаборатория киностудия "
    "гимназия почта остановка академия школа редакция аптека".split())
SHIFT = DOMAIN - 1


def test_catalogue():
    for m in range(-257, 65536):
        assert message(payload(m)) == m
    assert payload(-257) is None
    assert payload(-256) == b"\0"
    assert letters(0) == b"aa"
    assert letters(675) == b"zz"
    assert 0 <= message(b"hu") < 676
    with pytest.raises(Refusal):
        message(b"")


def test_all_questions_small():
    b = prepare(STORY)
    assert b.q <= 4*comb(len(b.items), 4) and b.q >= 676
    assert len(FRAMES) == 144
    for q in range(b.q):
        a, c, u, v = b._roles(q)
        assert int(a < u < c) + int(a < v < c) == 1
        assert (a < u < c) == (q % 2 == 0)
        assert b.locate(b.render(q, q%144)) == q
    for j in range(len(FRAMES)):
        for q in range(4):
            question = b.render(q, j)
            r = b.rank(question)
            assert b.issue(r, 0) == (question, 1 + q % 2)


def test_capacity_and_null_bound():
    assert price(0).messages == 0
    assert price(999).messages == 0
    assert price(1001).messages == 1
    assert price(933001).messages == 933
    assert price(65793001).messages == 65793
    b = prepare(STORY)
    alpha = Fraction(1, 100)
    for m in (-257, -256, -1, 0, 208, 675):
        text = b.encode(payload(m), SHIFT, alpha=alpha)
        assert text.startswith(STORY)
        assert read(text, SHIFT, alpha=alpha) == payload(m)
    with pytest.raises(Refusal):
        b.encode(b"hu", SHIFT)
    offer = price(b.g, alpha)
    r = 4708
    accepted = [(r + 257-i) % b.g for i in range(offer.messages)]
    probs = [Fraction(DOMAIN//b.g + (s < DOMAIN % b.g), DOMAIN) for s in accepted]
    assert len(set(accepted)) == offer.messages
    assert sum(probs) <= offer.bound <= alpha


def test_long_and_known():
    b = prepare(LONG)
    for raw in (None, b"\x00", b"hu", b"\xff", b"az", b"zz"):
        text = b.encode(raw, 132)
        assert read(text, 132) == raw
        with pytest.raises(Refusal):
            read(text, 132+66000)
    for raw in (b"\x00\x00", b"\xff\xff", b"\x00a"):
        text = b.encode(raw, SHIFT, alpha=.05)
        assert read(text, SHIFT, alpha=.05) == raw
    for m in range(676):
        text = b.encode(letters(m), SHIFT, known=True)
        assert read(text, SHIFT, known=True) == letters(m)
        assert read(text, SHIFT) == letters(m)
    with pytest.raises(Refusal):
        b.encode(b"w", SHIFT, known=True)
    with pytest.raises(Refusal):
        Book("Он родился.").encode(b"hu", 0)


def test_frame_changes_and_malformed():
    b = prepare(LONG)
    text = b.encode(b"hu", SHIFT)
    q = text[len(LONG):].strip()
    assert read(LONG + "  " + q.upper().replace("—", ":").replace("Ё", "Е"), SHIFT) == b"hu"
    s = LONG + " Скажите, " + q[0].lower() + q[1:]
    assert read(s, SHIFT, known=True) == b"hu"
    with pytest.raises(Refusal):
        read(s, SHIFT)
    with pytest.raises(Refusal):
        b.locate(" ".join([b.items[0].nom]*4))
    with pytest.raises(Refusal):
        b.locate(" ".join(b.items[i].nom for i in b.tuples[0]))
    with pytest.raises(Refusal):
        read(q, 0)
    assert len(set(words(b.render(3, f)) for f in range(144))) == 144
