"""Finite transition checks plus end-to-end search and reading."""

from fractions import Fraction
from itertools import combinations
import re

import pytest

from wassermark import meaning_ladder as old
from wassermark import meaning_unordered as engine
from wassermark.meaning_orbit import SIZE
from wassermark.meaning_text import CannotWrite, Edit, apply
from wassermark.word_payload import BinaryBasis

from .codec import H9s, H10, P9, P10, P10s, PROFILES, S205, fifth
from .study import diagnose, exact_p


def test_fifth_sums_identify_unordered_pairs_including_zero():
    assert set(map(fifth, range(SIZE))) == set(range(SIZE))
    pairs = {(x ^ y, fifth(x) ^ fifth(y)) for x, y in combinations(range(SIZE), 2)}
    assert len(pairs) == 8128


@pytest.mark.parametrize("p", PROFILES, ids=lambda p: p.name)
def test_all_changes(p):
    data = 0x123405AF
    centre = data << p.checks
    for x in range(SIZE):
        for y in range(SIZE):
            diff = p.columns[x] ^ p.columns[y]
            remaining = {x % p.q} ^ {y % p.q}
            assert p.correct(centre ^ diff) == old.Reading(data, len(remaining - {0}))
            if diff and not p.odd:
                # The eighth marker bit is separate from the fifth power.
                assert p.correct(centre ^ diff ^ (1 << 7)) is None
                if len(remaining - {0}) == 2:
                    assert p.correct(centre ^ diff ^ (1 << (p.guard + p.a))) is None


@pytest.mark.parametrize("p", PROFILES, ids=lambda p: p.name)
def test_all_singles_with_every_free_suffix_and_clean_rule(p):
    for b in range(1 << p.b):
        centre = (0xFFFF << p.checks) | (b << (p.guard + p.a))
        for x in range(SIZE):
            assert p.correct(centre ^ p.columns[x]) == old.Reading(
                0xFFFF, int(x % p.q != 0)
            )
        for a in range(p.q):
            expected = old.Reading(0xFFFF, 0) if a == 0 or p.level0 else None
            assert p.correct(centre | (a << p.guard)) == expected


@pytest.mark.parametrize("p", PROFILES, ids=lambda p: p.name)
def test_exact_acceptance_and_rank(p):
    # Independently enumerate the accepted prefixes and possible suffixes.
    suffixes = 1 << p.b
    clean = {a << p.guard for a in (range(p.q) if p.level0 else (0,))}
    mask = (1 << (p.a + p.guard)) - 1
    singles = {p.columns[x] & mask for x in range(1, p.q)}
    assert not (clean & singles)
    pairs = {d & ((1 << p.checks) - 1) for d in p.doubles.values()}
    assert not ((clean | singles) & {d & mask for d in pairs})
    count = len(clean | singles) * suffixes + len(pairs)
    assert Fraction(count, 1 << p.checks) == p.acceptance
    for depth in (1, 2):
        basis = BinaryBasis()
        for i, col in enumerate(p.columns):
            basis.add(p.project(col, depth) % (1 << p.width(depth)), i)
        assert basis.rank == p.width(depth)


def test_same_cost_or_explicitly_looser():
    assert S205.acceptance == P10.acceptance == Fraction(40641, 16777216)
    assert P9.acceptance == 2 * P10.acceptance
    assert P10s.acceptance < H10.acceptance < H9s.acceptance < P10.acceptance


@pytest.mark.parametrize("p", PROFILES, ids=lambda p: p.name)
@pytest.mark.parametrize("d", (1, 2))
def test_exact_problem_given_to_both_unchanged_searches(p, d, monkeypatch):
    width = p.width(d)
    mask = (1 << width) - 1
    payload = 0xAE03
    start = p.fold(range(42))
    groups = [
        [engine.Option(0, 0, ()), engine.Option(p.columns[x], 1, ())]
        for x in range(1, 48)
    ]
    seen = []

    def inspect(options, goal, n, budget=None):
        assert n == width and budget in (17, None)
        assert goal == ((p.project(start, d) ^ (payload << (n - 16))) & mask)
        for actual, expected in zip(options, groups, strict=True):
            for op, raw in zip(actual, expected, strict=True):
                assert op.step & mask == p.project(raw.step, d) & mask
        seen.append(budget)

    monkeypatch.setattr(engine, "solve", inspect)
    monkeypatch.setattr(engine, "grouped", inspect)
    assert p._candidate("Текст.", (start, groups), payload, d) is None
    assert seen == [17, None]


def fixture():
    # The same public synthetic construction as test_meaning_release209.natural.
    text = " ".join(
        f"К месту стоянки возвратились {i} участников экспедиции."
        for i in range(25, 115)
    )
    bank = [
        Edit(*m.span(), "вернулись", 1, "forms") for m in re.finditer("возвратились", text)
    ]
    return text, bank


def test_original_sender_and_parity_witness():
    text, bank = fixture()
    assert S205.columns == old.COLUMNS and S205.shift == old.SHIFT
    state = S205.geometry(text, bank)
    assert diagnose(S205, state, "00ad") == dict(rank=32, outside=True, blocked=True)
    assert engine.send16(text, "00ad", bank) is None
    with_extra = text + " Жители города ждали."
    packet = engine.send16(with_extra, "00ad", bank)
    assert packet and S205.send16(with_extra, "00ad", bank) == packet


@pytest.mark.parametrize("p", PROFILES[1:], ids=lambda p: p.name)
def test_real_sender_on_formerly_blocked_text(p):
    text, bank = fixture()
    state = p.geometry(text, bank)
    assert diagnose(p, state, "00ad") == dict(
        rank=p.width(1), outside=False, blocked=False
    )
    packet = p.send16(text, "00ad", bank, geometry=state)
    assert packet and packet.width == p.width(2)
    assert apply(text, packet.edits) == packet.text
    parts = packet.text[:-1].split(". ")[::-1]
    assert p.read16(". ".join(parts[1:])).message == "00ad"
    parts[0] = "На следующий день участники вышли в путь"
    assert p.read16(". ".join(parts)).message == "00ad"


def test_invalid_and_empty():
    assert P10.read16("") is None and P10.send16("", "abc0", []) is None
    with pytest.raises(CannotWrite):
        P10.send16("Слова.", "ABCD", [])


def test_exact_p():
    assert exact_p(0, 0) == 1
    assert exact_p(1, 1) == 1
    assert exact_p(6, 0) == exact_p(0, 6) == 1 / 32
