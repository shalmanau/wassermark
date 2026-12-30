"""Contract tests for the experimental, directed S90 proposal lattice."""
from collections import Counter
from dataclasses import replace
import os
import re

import pytest

from wassermark import meaning_permute as mp
from wassermark.meaning_syntax import SyntaxEdit, _Node

requires_models = pytest.mark.skipif(
    not os.environ.get("WASSERMARK_UDPIPE"), reason="optional local UDPipe 2.5 models"
)


def _tree():
    return (
        _Node("Летом", "лето", "NOUN", "Case=Ins", 2, "obl"),
        _Node("дети", "ребёнок", "NOUN", "Case=Nom", 2, "nsubj"),
        _Node("собирали", "собирать", "VERB", "VerbForm=Fin", -1, "root"),
        _Node("грибы", "гриб", "NOUN", "Case=Acc", 2, "obj"),
        _Node(".", ".", "PUNCT", "_", 2, "punct"),
    )


def _move(tree, order):
    def mapped(j, i):
        old = tree[i]
        return replace(old, head=order.index(old.head) if old.head >= 0 else -1,
                       word=old.word.lower() if j else old.word.capitalize())
    return tuple(mapped(j, i) for j, i in enumerate(order))


def test_edit_contract_and_reparse(monkeypatch, tmp_path):
    base = _tree()
    order = (1, 2, 3, 0, 4)
    moved = _move(base, order)
    outputs = {tuple(n.word for n in sample): sample for sample in (base, moved)}

    class Parser:
        def parse(self, words):
            return outputs.get(words, ())

    monkeypatch.setattr(mp, "_load", lambda *args: Parser())
    result = mp.search("Летом дети собирали грибы.", model_dir=tmp_path)
    assert result.proposed >= result.parsed > 1
    assert result.accepted == result.exact == len(result.edits) == 1
    assert isinstance(result.edits[0], SyntaxEdit)
    assert result.edits[0].text == "Дети собирали грибы летом."
    assert result.edits[0].kind.startswith("permute-")
    assert result.edits[0].cost > 0


def test_repeated_words_keep_occurrence_identity():
    base = _tree()
    base = (*base[:3], replace(base[3], word="дети"), base[-1])
    order = (3, 2, 1, 0, 4)
    moved = _move(base, order)
    assert mp._quality(base, moved, order, "local") == 0
    assert mp._quality(base, moved, (1, 2, 3, 0, 4), "local") is None


@pytest.mark.parametrize(("i", "change"), [
    (1, dict(head=0)), (1, dict(rel="obj")), (1, dict(feats="Case=Acc")),
    (2, dict(pos="NOUN")), (3, dict(rel="nsubj")), (0, dict(head=1)),
    (3, dict(word="ягоды")),
])
def test_role_and_word_mismatch_fails_closed(i, change):
    base = _tree()
    moved = (*base[:i], replace(base[i], **change), *base[i+1:])
    assert mp._quality(base, moved, tuple(range(len(base))), "local") is None


def test_relaxed_feature_change_is_marked_separately():
    base = _tree()
    changed = (replace(base[0], feats="Case=Ins|Number=Sing"), *base[1:])
    assert mp._quality(base, changed, tuple(range(len(base))), "local") > 0
    assert mp._quality(base, changed, tuple(range(len(base))), "coordinate") is None


def test_preverbal_negation_cannot_move_alone():
    tree = _tree()
    tree = (tree[0], _Node("не", "не", "PART", "Polarity=Neg", 2, "advmod"), *tree[2:])
    groups = mp._groups(tree, 2, "ru")
    assert next(g for g in groups if g.role == "v").ids == (1, 2)
    assert not mp._bound(tree, (1, 0, 2, 3, 4))
    assert mp._bound(tree, (1, 2, 3, 0, 4))


def test_english_does_not_invert_subject_object_or_verb():
    tree = _tree()
    groups = mp._groups(tree, 2, "en")
    for order in mp._orders(len(groups)):
        if mp._price(tree, groups, order, "en") is not None:
            assert [j for j in order if j in (1, 2, 3)] == [1, 2, 3]


@pytest.mark.parametrize("text", [
    "", "Кратко.", "Дети пришли. Мы ушли.", "Дети  играли в саду.",
    "Дети играли в саду?", "Дети\nиграли в саду.", "В музее «открыли зал.",
    "Они посетили https://example.com/.", "Дети " + "играли " * 92 + "тут.",
])
def test_out_of_scope_is_no_edit(text, monkeypatch):
    monkeypatch.delenv("WASSERMARK_UDPIPE", raising=False)
    assert mp.permutations(text) == ()


def test_model_errors_are_distinct_from_no_edits(monkeypatch):
    monkeypatch.delenv("WASSERMARK_UDPIPE", raising=False)
    with pytest.raises(RuntimeError, match="WASSERMARK_UDPIPE"):
        mp.permutations("Дети играли в саду.")
    with pytest.raises(ValueError):
        mp.permutations("Heute scheint die Sonne.", "de")


@requires_models
@pytest.mark.parametrize(("lang", "text", "expected"), [
    ("ru", "В Москве открылась новая библиотека.", "Новая библиотека открылась в Москве."),
    ("ru", "По словам врача, дети почувствовали себя лучше.", "Дети, по словам врача, почувствовали себя лучше."),
    ("ru", "Эксперты исследовали почву и воду.", "Эксперты исследовали воду и почву."),
    ("en", "They arrived on Tuesday.", "On Tuesday, they arrived."),
    ("en", "In London, the company opened a new office.", "The company opened a new office in London."),
])
def test_local_models_preserve_words_and_report_stages(lang, text, expected):
    result = mp.search(text, lang)
    assert result.proposed >= result.parsed >= result.accepted >= result.exact >= 0
    assert len(result.edits) <= min(24, result.accepted)
    assert result.edits == tuple(sorted(result.edits, key=lambda e: (e.cost, e.text)))
    assert expected in {item.text for item in result.edits}
    assert len({item.text for item in result.edits}) == len(result.edits)
    source = Counter(re.findall(r"\w+", text.casefold()))
    for item in result.edits:
        assert item.text != text
        assert Counter(re.findall(r"\w+", item.text.casefold())) == source


@requires_models
def test_nested_clause_and_quoted_material():
    source = "Он сказал, что в Москве открылась новая библиотека."
    assert any(e.text.startswith("Он сказал, что новая библиотека")
               for e in mp.permutations(source))
    quote = "«Летом дети собирали грибы в лесу»"
    for edit in mp.permutations(f"В школе дети читали рассказ {quote}."):
        assert quote in edit.text
    for edit in mp.permutations("В 2018 году завод выпустил 200 машин."):
        assert re.findall(r"\d+", edit.text) == ["2018", "200"]
