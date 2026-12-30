"""Small parser-independent checks and optional real-model regressions."""
from collections import Counter
from dataclasses import replace
import os
import re

import pytest

from wassermark import meaning_syntax as syntax

MODELS = os.environ.get("WASSERMARK_UDPIPE")
requires_models = pytest.mark.skipif(not MODELS, reason="optional local UDPipe 2.5 models")


def _fixture():
    n = syntax._Node
    return (
        n("В", "в", "ADP", "_", 1, "case"),
        n("городе", "город", "NOUN", "Case=Loc", 3, "obl"),
        n("она", "она", "PRON", "Case=Nom", 3, "nsubj"),
        n("жила", "жить", "VERB", "VerbForm=Fin", -1, "root"),
        n(".", ".", "PUNCT", "_", 3, "punct"),
    )


def _reorder(tree, order):
    def moved(pos, old):
        node = tree[old]
        word = node.word.capitalize() if not pos else node.word.lower()
        head = order.index(node.head) if node.head >= 0 else -1
        return replace(node, word=word, head=head)
    return tuple(moved(pos, old) for pos, old in enumerate(order))


def test_reader_reconstructs_both_sides_without_original(monkeypatch, tmp_path):
    a = "В городе она жила."
    b = "Она жила в городе."
    tree = _fixture()
    moved = _reorder(tree, (2, 3, 0, 1, 4))

    class Parser:
        def parse(self, words):
            return {tuple(n.word for n in group): group for group in (tree, moved)}.get(words, ())

    monkeypatch.setattr(syntax, "_load", lambda *args: Parser())
    assert syntax.syntax_options(a, model_dir=tmp_path) == tuple(sorted((a, b)))
    assert syntax.syntax_options(b, model_dir=tmp_path) == tuple(sorted((a, b)))
    assert syntax.syntax_candidates(a, model_dir=tmp_path) == (b,)


def test_dependency_identity_is_stricter_than_token_identity():
    tree = _fixture()
    order = (2, 3, 0, 1, 4)
    moved = _reorder(tree, order)
    assert syntax._subtree(tree, 1) == (0, 1)
    assert syntax._same_tree(tree, moved, order)
    assert syntax._aligned(tree, moved, order)
    for change in (dict(head=0), dict(feats="Case=Gen"), dict(rel="obj"), dict(pos="ADJ")):
        bad = (*moved[:3], replace(moved[3], **change), moved[4])
        assert not syntax._same_tree(tree, bad, order)
        assert not syntax._aligned(tree, bad, order)
    assert not syntax._aligned(tree, moved[1:], order[1:])
    assert not syntax._aligned(tree, moved, (2, 3, 0, 0, 4))
    assert not syntax._aligned(tree, moved, (2, 3, 0, "а", 4))


def test_discontinuous_span_is_not_movable():
    tree = _fixture()
    tree = (replace(tree[0], head=2), *tree[1:])
    assert not syntax._subtree(tree, 2)


@pytest.mark.parametrize("s", [
    "", "Кратко.", "Пошёл дождь. В саду играли дети.", "В саду\nиграли дети.",
    "В  саду дети играли.", "Дети на https://example.com/.", "В саду играли дети?",
    "В саду «играли дети.", "В саду " + "играли " * 85 + "дети.",
])
def test_unsupported_text_is_an_identity_without_models(s, monkeypatch):
    monkeypatch.delenv("WASSERMARK_UDPIPE", raising=False)
    assert syntax.syntax_options(s) == (s,)
    assert syntax.syntax_candidates(s) == ()


def test_missing_models_and_unknown_languages_are_explicit(monkeypatch):
    monkeypatch.delenv("WASSERMARK_UDPIPE", raising=False)
    for function in (syntax.syntax_options, syntax.syntax_candidates):
        with pytest.raises(ValueError):
            function("The team returned to Paris.", "fr")
        with pytest.raises(RuntimeError, match="WASSERMARK_UDPIPE"):
            function("В Москве открылась новая библиотека.")


def test_morphological_inflection_is_from_the_same_lexeme():
    pytest.importorskip("pymorphy3")
    assert syntax._inflect("работал", {"VERB", "past"}, {"PRTF", "past", "actv", "plur", "nomn"}) == "работавшие"
    assert syntax._inflect("работал", {"PRTF"}, {"VERB", "past"}) is None


@requires_models
def test_changed_weights_rejected(tmp_path):
    pytest.importorskip("ufal.udpipe")
    (tmp_path / "russian-syntagrus.udpipe").write_bytes(b"not a model")
    with pytest.raises(ValueError, match="weights"):
        syntax.syntax_candidates("В Москве открылась новая библиотека.", model_dir=tmp_path)


@requires_models
@pytest.mark.parametrize(("language", "text", "expected"), [
    ("ru", "В 2010 году завод выпустил новую машину.", "Завод выпустил новую машину в 2010 году."),
    ("en", "In London, the company opened a new office.", "The company opened a new office in London."),
])
def test_real_parser_mutual_classes(language, text, expected):
    options = syntax.syntax_options(text, language)
    assert text in options and expected in options
    assert options == tuple(sorted(set(options)))
    for version in options:
        assert syntax.syntax_options(version, language) == options


@requires_models
@pytest.mark.parametrize(("language", "text", "expected"), [
    ("ru", "В Москве открылась новая библиотека.", "Новая библиотека открылась в Москве."),
    ("ru", "Эксперты исследовали почву и воду.", "Эксперты исследовали воду и почву."),
    ("ru", "По словам врача, дети почувствовали себя лучше.", "Дети, по словам врача, почувствовали себя лучше."),
    ("ru", "Завод был также закрыт.", "Завод также был закрыт."),
    ("en", "The team brought flour and sugar.", "The team brought sugar and flour."),
    ("en", "They arrived on Tuesday.", "On Tuesday, they arrived."),
])
def test_whole_phrase_moves_keep_the_words(language, text, expected):
    edits = syntax.syntax_edits(text, language)
    assert expected in [e.text for e in edits]
    assert all(0 <= e.cost <= f.cost for e, f in zip(edits, edits[1:]))
    words = lambda t: Counter(re.findall(r"\w+", t.casefold()))
    assert all(text != e.text and words(text) == words(e.text) for e in edits)


@requires_models
@pytest.mark.parametrize(("language", "text", "expected"), [
    ("ru", "Сотрудники, которые работали в архиве, подготовили отчёт.",
     "Сотрудники, работавшие в архиве, подготовили отчёт."),
    ("ru", "Плотина, построенная в прошлом году, выдержала испытание.",
     "Плотина, которая была построена в прошлом году, выдержала испытание."),
    ("en", "She said the team would return to London.", "She said that the team would return to London."),
    ("en", "He said that she would join the team.", "He said she would join the team."),
])
def test_licensed_changes_to_grammatical_form(language, text, expected):
    if language == "ru":
        pytest.importorskip("pymorphy3")
    assert expected in syntax.syntax_candidates(text, language)


@requires_models
@pytest.mark.parametrize(("language", "text"), [
    ("ru", "Только в прошлом году они открыли библиотеку."),
    ("ru", "В 2020 году он не открыл школу."),
    ("ru", "Дома, которые построили дети, стоят у дороги."),
    ("ru", "Он сказал: «В 2020 году Мария открыла школу»."),
    ("ru", "Скорость составила 100 километров в час."),
    ("ru", "Сначала в Москве открыли школу, затем в Твери запустили новый завод."),
    ("en", "The team did not return to London in 2015."),
    ("en", "The report describes changes in living conditions."),
])
def test_real_parser_scope_and_attachment_guards(language, text):
    assert syntax.syntax_candidates(text, language) == ()
