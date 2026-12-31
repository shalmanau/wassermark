"""Contract checks for the experimental Russian predicate alternatives (S176)."""

from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from wassermark import meaning_structure as structure
from wassermark.meaning_native import prepare
from wassermark.meaning_syntax import _Node
from wassermark.meaning_text import apply


def _install(monkeypatch, *trees):
    mapping = {tuple(n.word for n in tree): tree for tree in trees}
    parser = SimpleNamespace(parse=lambda words: mapping.get(words, ()))
    monkeypatch.setattr(structure, "_load", lambda *_: parser)


def _personal():
    return (
        _Node("Иван", "иван", "PROPN", "Case=Nom", 2, "nsubj"),
        _Node("его", "он", "PRON", "Case=Acc|Person=3", 2, "obj"),
        _Node("опередил", "опередить", "VERB", "VerbForm=Fin|Mood=Ind", -1, "root"),
        _Node(".", ".", "PUNCT", "_", 2, "punct"),
    )


def test_whole_graph_alignment_and_offsets(monkeypatch, tmp_path):
    t = _personal()
    moved = (replace(t[0], head=1), t[2], replace(t[1], head=1), replace(t[3], head=1))
    prefix = "Итоги соревнования.\n\n"
    text = prefix + "Иван его опередил."
    _install(monkeypatch, t, moved)
    (e,) = structure.edits(text, tmp_path)
    assert e.kind == "structure-personal"
    assert text[e.start : e.end] == "его опередил"
    assert apply(text, [e]) == prefix + "Иван опередил его."
    assert len(prepare(text, [e, e])) == 1
    assert not structure.edits(text.replace("его опередил", "его\u00a0опередил"), tmp_path)
    # A changed attachment outside the swapped words must also block the edit.
    _install(monkeypatch, t, (*moved[:-1], replace(moved[-1], head=2)))
    assert not structure.edits(text, tmp_path)


def test_dialogue_and_cross_sentence_quotes_stay_locked(monkeypatch, tmp_path):
    t = _personal()
    moved = (replace(t[0], head=1), t[2], replace(t[1], head=1), replace(t[3], head=1))
    _install(monkeypatch, t, moved)
    assert not structure.edits(
        "Она написала: «Был забег. Иван его опередил. Я это видела».", tmp_path
    )
    assert not structure.edits("— Иван его опередил.", tmp_path)


def test_reserved_positions_and_sequence_repetition(monkeypatch, tmp_path):
    tree = (
        _Node("Он", "он", "PRON", "Case=Nom", 1, "nsubj"),
        _Node("окончил", "окончить", "VERB", "VerbForm=Fin", -1, "root"),
        _Node("школу", "школа", "NOUN", "Case=Acc", 1, "obj"),
        _Node(",", ",", "PUNCT", "_", 5, "punct"),
        _Node("затем", "затем", "ADV", "_", 5, "advmod"),
        _Node("училище", "училище", "NOUN", "Case=Acc", 2, "conj"),
        _Node(".", ".", "PUNCT", "_", 1, "punct"),
    )
    _install(monkeypatch, tree)
    text = "Он окончил школу, затем училище."
    (e,) = structure.edits(text, tmp_path)
    assert apply(text, [e]) == "Он окончил школу, а затем училище."
    assert len(structure.edits(text + " " + text, tmp_path)) == 1
    assert not structure.edits("Он ушёл, а затем вернулся. " + text, tmp_path)
    monkeypatch.setattr(
        structure, "_salient_time", lambda *_: [SimpleNamespace(kind="sequence", a=4)]
    )
    assert not structure.edits(text, tmp_path)


def test_past_agreement_and_unique_date(monkeypatch, tmp_path):
    tree = (
        _Node("В", "в", "ADP", "_", 2, "case"),
        _Node("2020", "2020", "NUM", "_", 2, "nummod"),
        _Node("году", "год", "NOUN", "Case=Loc", 4, "obl"),
        _Node("впервые", "впервые", "ADV", "_", 4, "advmod"),
        _Node("издана", "издать", "VERB", "Variant=Short|Voice=Pass|Aspect=Perf", -1, "root"),
        _Node("книга", "книга", "NOUN", "Case=Nom", 4, "nsubj:pass"),
        _Node(".", ".", "PUNCT", "_", 4, "punct"),
    )
    future = (tree[0], replace(tree[1], word="2030"), *tree[2:])
    foreign_date = (*tree[:2], replace(tree[2], head=5, rel="nmod"), *tree[3:])
    _install(monkeypatch, tree, future)
    monkeypatch.setattr(structure, "_dated_passive", lambda *_: [])
    tag = SimpleNamespace(POS="PRTS", aspect="perf", tense="past", number="sing", gender="femn")
    parsed = SimpleNamespace(is_known=True, tag=tag)
    monkeypatch.setattr(
        structure, "_morphology", lambda: SimpleNamespace(parse=lambda word: [parsed])
    )
    text = "В 2020 году впервые издана книга."
    (e,) = structure.edits(text, tmp_path)
    assert apply(text, [e]) == "В 2020 году впервые была издана книга."
    assert not structure.edits(text.replace("2020", "2030"), tmp_path)
    _install(monkeypatch, foreign_date)
    assert not structure.edits(text, tmp_path)
    _install(monkeypatch, tree)
    monkeypatch.setattr(
        structure, "_dated_passive", lambda *_: [SimpleNamespace(kind="copula", a=4)]
    )
    assert not structure.edits(text, tmp_path)


def test_no_marker_skips_parser(monkeypatch, tmp_path):
    monkeypatch.setattr(structure, "_load", lambda *_: pytest.fail("Unexpected parser call"))
    assert not structure.edits("Он закончил школу.", tmp_path)
    assert not structure.edits("The book was published in 2010.", tmp_path)


@pytest.mark.skipif(not os.environ.get("WASSERMARK_UDPIPE"), reason="optional UDPipe weights")
def test_real_parser_contract(tmp_path):
    folder = Path(os.environ["WASSERMARK_UDPIPE"])
    (tmp_path / "parser").symlink_to(folder.resolve(), target_is_directory=True)
    for source, dest in (
        ("Он внёс свой вклад в развитие спорта.", "Он внёс вклад в развитие спорта."),
        ("Она прекратила своё существование.", "Она прекратила существование."),
        ("Иван его опередил.", "Иван опередил его."),
        ("Он перестал её посещать.", "Он перестал посещать её."),
        (
            "В 2020 году комиссия была создана, а её председатель был избран в январе.",
            "В 2020 году комиссия создана, а её председатель был избран в январе.",
        ),
    ):
        generated = structure.edits(source, tmp_path)
        assert generated == structure.edits(source, tmp_path)
        assert dest in {apply(source, [e]) for e in prepare(source, generated)}, source
    for source in (
        "Он выяснил, после чего ушёл сосед.",
        "Он вносит свой вклад в банк.",
        "Он начал своё расследование.",
        "Она позволяет ей уйти.",
        "Начальник заставил её заниматься.",
        "Начальник заставил её написать письмо.",
        "Иван обещал ей приехать.",
        "Иван решил её пригласить на её праздник.",
        "Он ехал в столицу, затем чтобы начать учёбу.",
        "В 2018 году театр был открыт с марта по октябрь.",
        "В 2022 году магазин закрыт по субботам.",
        "В 2018 году был бы основан театр.",
        "В 2018–2019 годах был зарегистрирован новый продукт.",
        "К 1 апреля 2003 года было построено два завода.",
        "Уже в 1931 году отделение было закрыто.",
        "В 2001 году завод не был введён в эксплуатацию.",
        "В 2030 году здесь построен новый город.",
        "«Иван его опередил».",
    ):
        assert not structure.edits(source, tmp_path), source
