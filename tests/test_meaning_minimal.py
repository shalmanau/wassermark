"""Public-protocol and linguistic invariants for the S133 selection experiment."""
from dataclasses import replace
from itertools import product
import re

import pytest

from research.meaning_minimal.rank import Ranker, Word, _change, repeats
from research.meaning_minimal.search import Plan, _join, _menus, select
from wassermark.meaning_protocol import read
from wassermark.meaning_sparse import Found
from wassermark.meaning_syntax import _Node
from wassermark.meaning_text import Edit, SEED, _Profile, apply


class Parser:
    """A stable tiny parser so ordinary tests need no optional UDPipe weights."""
    def parse(self, words):
        return tuple(_Node(w, w.casefold(), "NOUN", "_", -1 if i == 0 else 0,
                           "root" if i == 0 else "dep") for i, w in enumerate(words))


def _edit(text, source, replacement):
    i = text.index(source)
    return Edit(i, i + len(source), replacement, 1.2, "model")


def test_preserve_governors_across_insertion_and_measure_modal_shift():
    old = (_Node("Лодка", "лодка", "NOUN", "Number=Sing", 1, "nsubj"),
           _Node("вышла", "выйти", "VERB", "Mood=Ind", -1, "root"))
    inserted = (replace(old[0], head=2), _Node("уже", "уже", "ADV", "_", 2, "advmod"), old[1])
    spans = [(1, 2, 1, 3)]
    result = _change(old, inserted, spans, 0)
    assert result.grammar == 0
    assert result.size > 0
    assert result.words[2].origin == 1
    assert result.words[1].origin is None
    changed = (replace(inserted[0], head=1), *inserted[1:])
    assert _change(old, changed, spans, 0).grammar > 0
    modal = (old[0], replace(old[1], word="выйди", feats="Mood=Imp"))
    diff = _change(old, modal, [(1, 2, 1, 2)], 0)
    assert diff.grammar >= 5
    assert diff.lexical < 1


def test_permutations_preserve_lemmas_but_pay_for_focus():
    old = (_Node("Утром", "утром", "ADV", "_", 1, "advmod"),
           _Node("светало", "светать", "VERB", "_", -1, "root"))
    new = (replace(old[1], word="Светало"), replace(old[0], word="утром", head=0))
    result = _change(old, new, [(0, 2, 0, 2)], 0)
    assert result.lexical == result.grammar == 0
    assert result.order > 0
    assert [w.origin for w in result.words] == [1, 0]


def test_unchanged_repetition_survives_offsets_and_new_phrases_count():
    before = [Word(s, "NOUN", i, i == 0)
              for i, s in enumerate("берег реки высокий берег ручья".split())]
    assert repeats(before, before) == (0, 0)
    assert repeats(before, [Word("левый", "ADJ", None, True), *before]) == (0, 0)
    changed = [*before[:-1], replace(before[-1], lemma="реки")]
    count, price = repeats(before, changed)
    assert count == 2  # noun and bigram, excluding the existing repetition
    assert price > 0


def test_joint_repetition_in_new_sentence_and_density():
    source = "Вечером начался дождь. Утром пошёл снег."
    a = _edit(source, "Вечером", "Вчера")
    b = _edit(source, "Утром", "Вчера")
    c = _edit(source, "дождь", "ливень")
    ranker = Ranker(source, [a, b, c], Parser())
    assert ranker.score(()).cost == 0
    assert ranker.score((a,)).repeats == ranker.score((b,)).repeats == 0
    assert ranker.score((a, b)).repeats == 1
    assert ranker.score((a, b)).cost > ranker.price[a] + ranker.price[b]
    assert ranker.score((a, c)).density > ranker.score((a, b)).density
    with pytest.raises(ValueError):
        ranker.score((a, a))


def test_menu_uses_original_intervals_and_keeps_adjacent_conflicts_out():
    source = "Дом стоит у реки. Виден лес."
    bank = [_edit(source, a, b) for a, b in [
        ("Дом", "Домик"), ("Дом", "Особняк"), ("стоит", "расположен"),
        ("реки", "воды"), ("Виден", "Заметен")]]
    ranker = Ranker(source, bank, Parser())
    profile = _Profile(ranker.parts, True, SEED)
    for menu in _menus(ranker, profile, 30):
        assert len({plan.delta for plan in menu}) == len(menu)
        for plan in menu:
            assert set(plan.edits) <= set(bank)
            assert len(set(plan.edits) & set(bank[:3])) <= 1
            if len(plan.edits) > 1:
                assert bank[3] in plan.edits


def test_bounded_join_matches_exhaustive_minimum_on_small_menus():
    bank = [Edit(i, i+1, "x") for i in range(8)]
    menus = [[Plan(0, 0, ()), Plan(i+1, delta, (bank[i],))]
             for i, delta in enumerate([3, 5, 6, 11, 12, 14, 17, 26])]
    optimal = {}
    for plans in product(*menus):
        value = price = 0
        for plan in plans:
            value ^= plan.delta
            price += plan.price
        optimal[value] = min(price, optimal.get(value, float("inf")))
    for target in range(33):
        results = list(_join(menus, target, 64, 10))
        if target in optimal:
            assert sum(bank.index(e) + 1 for e in results[0]) == optimal[target]
        else:
            assert not results


def test_end_to_end_common_reader_original_costs_and_protection():
    source = " ".join(f"Дом{i} виден издалека." for i in range(36))
    bank = [Edit(*m.span(), "Посёлок" + str(i), 1.2, "model")
            for i, m in enumerate(re.finditer(r"Дом\d+", source))]
    ranker = Ranker(source, bank, Parser())
    winner, baseline, count = select(ranker, "h")
    assert winner and baseline and count > 0
    assert winner.order() <= baseline.order()
    assert winner.packet.protected
    assert set(winner.packet.edits) <= set(bank)
    assert winner.packet.text == apply(source, winner.packet.edits)
    assert read(winner.packet.text) == Found("h", "A", False)
    assert select(ranker, "") == (None, None, 0)


def test_refuse_cross_sentence_or_no_supported_writes():
    source = "День. Вечер."
    with pytest.raises(ValueError):
        Ranker(source, [_edit(source, "День. Вечер", "Утро")], Parser())
    assert select(Ranker(source, [], Parser()), "да") == (None, None, 0)


def test_real_compact_fallback_restores_all_original_edit_fields():
    # One sentence cannot carry protected A here. Only its first and last
    # transitions are visible to D, regardless of the choice of middle words.
    source = " ".join(f"Форма{i} слово{i}" for i in range(29)) + "."
    bank = [Edit(*m.span(), "Запись" + str(i), 1 + i/100, "model")
            for i, m in enumerate(re.finditer(r"Форма\d+", source))]
    ranker = Ranker(source, bank, Parser())
    winner, baseline, count = select(ranker, "да")
    assert baseline and winner and count > 0
    assert winner.method == "B" and not winner.packet.protected
    assert winner.order() <= baseline.order()
    assert set(winner.packet.edits) <= set(bank)
    assert read(winner.packet.text) == Found("да", "B", False)


def test_tight_budget_retains_consistent_back_pointers():
    bank = [Edit(i, i + 1, "x") for i in range(14)]
    menus = [[Plan(0, 0, ()), Plan(i+1, 1 << i, (e,))] for i, e in enumerate(bank)]
    assert list(_join(menus, 3, 3, 4)) == [tuple(bank[:2])]
    assert not list(_join(menus, 1 << 13, 3, 4))
