"""S58c invariants exercised before opening the locked study inputs."""
from itertools import combinations
from fractions import Fraction

import pytest

from . import meaning as m


SOURCE = (
    "Ирина росла в портовом городе. "
    "Отец катал её на парусной лодке. "
    "В школе она собирала модели кораблей. "
    "Выпускную работу Ирина посвятила старинным парусам. "
    "После учёбы она устроилась в музей. "
    "По воскресеньям туда приходили будущие моряки. "
    "Сейчас она ведёт детский кружок."
)


def test_capacity():
    assert m.F == len(m.INV) == 23474
    assert len(m.HEADS) == 188
    for clauses in m.BY_LENGTH.values():
        for (_, a), (_, b) in combinations(clauses, 2):
            assert m._near(a, b, len(a)) >= 3
    for n in range(2, 33):
        a = m.space((9,)*n)
        assert a.g == m.F*n*(n-1)
        assert a.k == 0 if n < 7 else a.k > 0
        atom = Fraction((m.DOMAIN+a.g-1)//a.g, m.DOMAIN)
        assert a.price <= m.ALPHA < a.price+m.LOW*atom
        for r in (0, 1, a.g//2, a.g-1):
            assert a.rank(*a.unrank(r)) == r
    with pytest.raises(ValueError):
        m.space((7,)*8, 0.02)


def test_read_write_and_corruption():
    w = m.Writer(SOURCE)
    s = 1234567
    for payload in (None, b"\x00", b"\xff", b"hu", b"az", b"zz"):
        sent = w.encode(payload, s)
        assert sent.startswith(SOURCE+" ")
        assert m.read(sent, s) == payload
        assert m.read(sent.upper().replace("«", "").replace("»", "").replace("Ё", "Е"), s) == payload
        for match in m.TOKEN.finditer(sent):
            corrupt = sent[:match.start()]+"пробное"+sent[match.end():]
            assert m.read(corrupt, s) == payload
        with pytest.raises(m.Refusal):
            m.read(sent, s+m.LOW*w.cap.k)
    for payload in (b"", b"\x00A", "я".encode(), b"abc"):
        with pytest.raises(m.Refusal):
            w.encode(payload, s)


def test_repeated_sentences():
    w = m.Writer(("Сейчас она ведёт детский кружок. "*8).strip())
    with pytest.raises(m.Refusal, match="гарантией"):
        w.encode(b"hu", 3)
    example = w.preference(500)
    with pytest.raises(m.Refusal, match="Неоднозначное"):
        m.parse(w.body+" "+example.query)
    with pytest.raises(m.Refusal, match="Мало"):
        m.Writer(("Сейчас она ведёт детский кружок. "*6).strip())


def test_independent_full_enumeration():
    # A two-sentence neighbourhood is small enough to enumerate all frames.
    stored = (m.words("Через год завершилась стройка"), m.words("Позже здесь заработал цех"))
    cap = m.space(tuple(map(len, stored)))
    w = m.Writer(SOURCE)
    h, k = m.PAIRS[13]
    second = m.HEADS[k].phrase.lower()
    link = "а" if m.HEADS[h].operation == m.HEADS[k].operation else "и"
    seq = m.HEADS[h].tokens+stored[0]+(link,)+m.words(second)+stored[1]
    varied = ("проверка",)+seq[1:]
    candidate = " ".join(varied)
    targets = set()
    for i, j in ((0, 1), (1, 0)):
        for f, (x, y) in enumerate(m.PAIRS):
            t, u = m.HEADS[x], m.HEADS[y]
            z = t.tokens+stored[i]+("а" if t.operation == u.operation else "и",)+u.tokens+stored[j]
            if len(z) == len(seq) and sum(a != b for a, b in zip(z, varied)) <= 2:
                targets.add(cap.rank(i, j, f))
    assert targets == {cap.rank(0, 1, 13)}
    assert m.rank_question(stored, candidate, cap, 2) in targets
    assert m.rank_question(stored, candidate, cap, 1) in targets
    assert w.cap.k == 1


def test_separate_price_and_public_lengths():
    w = m.Writer(SOURCE, alpha=Fraction(1, 100))
    assert w.cap.k > m.Writer(SOURCE).cap.k
    sent = w.encode(b"hu", m.DOMAIN-1)
    assert m.read(sent, m.DOMAIN-1, alpha=.01) == b"hu"
    with pytest.raises(m.Refusal):
        w.encode(b"hu", m.DOMAIN)
    with pytest.raises(m.Refusal):
        m.read("слово "*5000, 1234)
    with pytest.raises(m.Refusal):
        m.Writer("Слишком короткий текст.")
