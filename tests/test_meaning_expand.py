"""Contracts for S194-D. No network calls, language models or user data needed."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from pathlib import Path
import os
import random

import pytest

from wassermark import meaning_expand as expansion
from wassermark.meaning_constructions import _Rule
from wassermark.meaning_select import Choice
from wassermark.meaning_syntax import _Node, parse_session
from wassermark.meaning_text import Edit, apply, words
from research.dense194.spacing import count


def _trees():
    predicate = _Node("выступили", "выступить", "VERB", "Number=Plur|Tense=Past|VerbForm=Fin", -1, "root")
    one = (
        _Node("Потом", "потом", "ADV", "_", 2, "advmod"),
        _Node("учёные", "учёный", "NOUN", "Case=Nom|Number=Plur", 2, "nsubj"),
        predicate,
    )
    two = (
        _Node("После", "после", "ADP", "_", 1, "case"),
        _Node("этого", "это", "PRON", "Case=Gen", 3, "obl"),
        replace(one[1], head=3),
        predicate,
    )
    return one, two


def test_collapse_keeps_external_links_but_not_internal_part_of_speech():
    one, two = _trees()
    x = expansion._collapsed(one, 0, 1)
    y = expansion._collapsed(two, 0, 2)
    assert x[0] == y[0] and x[1][0] == y[1][0]
    assert x[1] != y[1]
    changed = two[:2] + (replace(two[2], head=1), two[3])
    assert expansion._collapsed(changed, 0, 2)[0] != x[0]


def test_two_outgoing_arcs_and_secondary_attachment_are_not_unary():
    one, two = _trees()
    assert expansion._collapsed(one, 0, 2) is None
    assert not expansion._single_boundary(one, 0, 2)
    assert expansion._single_boundary(two, 0, 2)
    changed = two[:2] + (replace(two[2], head=0), two[3])
    assert not expansion._single_boundary(changed, 0, 2)


def test_quote_guard_is_local_and_length_preserving():
    quoted = "Собеседница сообщила следующее:\nМы продолжим работу. Затем откроем архив."
    source = quoted + "\n\nЗдание построили в прошлом году."
    mask = bytearray(len(source))
    expansion._quotations(source, mask)
    assert len(mask) == len(source)
    assert not any(mask[: source.index("Мы")])
    assert all(mask[source.index("Мы") : len(quoted)])
    assert not any(mask[len(quoted) :])
    own = "Мы проводили опрос. Потом обсудили ответы."
    mask = bytearray(len(own))
    expansion._quotations(own, mask)
    assert not any(mask)


def test_repetition_guard_uses_both_neighbours_and_already_seen_edits():
    source = "Тем не менее он пришёл. Однако встреча уже закончилась."
    i = source.index("Однако")
    edit = Edit(i, i + 6, "Тем не менее", 1.3, "expand-lex-adv")
    assert expansion._echo(source, edit, {})
    source = "Однако заседание началось. Однако доклад задержался."
    i = source.rindex("Однако")
    seen = {}
    assert not expansion._echo(source, replace(edit, start=0, end=6), seen)
    assert expansion._echo(source, replace(edit, start=i, end=i + 6), seen)


def test_shared_nominal_governor_is_not_a_free_pair():
    t = (
        _Node("Охрана", "охрана", "NOUN", "Case=Nom", -1, "root"),
        _Node("лесов", "лес", "NOUN", "Case=Gen|Number=Plur", 0, "nmod"),
        _Node("и", "и", "CCONJ", "_", 3, "cc"),
        _Node("парков", "парк", "NOUN", "Case=Gen|Number=Plur", 1, "conj"),
    )
    rule = _Rule(1, 4, "как лесов, так и парков", "both", 1.6)
    assert not expansion._structural_hinge(t, rule)


def test_participle_chain_cannot_be_split_at_one_modifier():
    noun = _Node("Здание", "здание", "NOUN", "Case=Nom|Gender=Neut|Number=Sing", 5, "nsubj")
    part = _Node("построенное", "построить", "VERB", "VerbForm=Part|Tense=Past|Voice=Pass", 0, "acl")
    t = (
        noun,
        _Node(",", ",", "PUNCT", "_", 2, "punct"),
        part,
        _Node("вчера", "вчера", "ADV", "_", 2, "advmod"),
        replace(part, word="ставшее", lemma="стать"),
        _Node("сгорело", "сгореть", "VERB", "VerbForm=Fin|Tense=Past", -1, "root"),
    )
    assert not expansion._structural_hinge(t, _Rule(2, 3, "которое было построено", "finite", 1.0))


def test_no_runtime_returns_no_options(tmp_path):
    assert not expansion.edits("Мы решили прогуляться в лесу.", tmp_path)
    assert not expansion.edits("", tmp_path)


def test_spacing_recurrence_against_brute_force():
    rng = random.Random(194)
    assert count([], []) == 1
    for _ in range(60):
        choices = []
        for i in range(rng.randrange(1, 9)):
            a = rng.randrange(14)
            choices.append(Choice(a, a + rng.randrange(1, 5), i + 1, 1.0))
        pairs = set(combinations(range(len(choices)), 2))
        conflicts = {p for p in pairs if rng.random() < 0.25}
        forbidden = {
            p
            for p in pairs
            if p in conflicts or max(choices[i].start for i in p) < min(choices[i].end for i in p)
        }
        expected = sum(
            not any(mask >> i & 1 and mask >> j & 1 for i, j in forbidden)
            for mask in range(1 << len(choices))
        )
        assert count(choices, conflicts) == expected
    with pytest.raises(ValueError):
        count([Choice(0, 1, 1, 1.0)], [(0, 0)])


def test_optional_smoke_and_frozen_quotes():
    folder = os.environ.get("WASSERMARK_EDITOR")
    if not folder:
        pytest.skip("set WASSERMARK_EDITOR for a local S154 runtime")
    sample = "Группа провела длительное исследование."
    text = sample + " Он ответил: «" + sample + "»."
    with parse_session():
        choices = expansion.edits(text, Path(folder))
    # A three-way choice at a single slot, including the original wording.
    assert len({edit.text for edit in choices}) >= 2
    assert len({(edit.start, edit.end) for edit in choices}) == 1
    for edit in choices:
        assert edit.end <= len(sample)
        assert words(apply(text, [edit])) != words(text)
        assert all(w.isprintable() for w in edit.text)
