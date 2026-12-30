"""Contract tests for the experimental S103 phrase scorer."""
from dataclasses import replace
import json

import pytest

from wassermark import meaning_phrases as mp
from wassermark.meaning_syntax import SyntaxEdit, _Node


def _profile():
    # A synthetic complete graph with one edge for testing entry, exit and
    # audit paths. These counts are fixtures, not a measured model.
    slot = {"B/VERB": 6}
    shape = {"BW": 8}
    node = dict(n=10, docs=8, layout=shape, left={"B": 8}, right={"VERB": 8},
                slot=slot, lw={}, rw={})
    evidence = dict(n=20, high=8, exact=8, contexts=14, slot=slot, layout=shape)
    sim = dict(position=[.95, .95], layout=[.95, .95], left=[.95, .95], right=[.95, .95],
               lw=[.88, .92], rw=[.86, .94], balance=.85, purity=.9, reciprocal=.9, exact=.4)
    edge = dict(u="обычно", v="как правило", h=24, mean=.8, multi=True, sources=1, verification=[0, 0, 2], ranks=[1, 1],
                baseline=True, sim=sim, evidence=[evidence, evidence])
    return dict(version=mp._VERSION, forms={"обычно": node, "как правило": node}, edges=[edge])


def _tree():
    return (
        _Node("Обычно", "обычно", "ADV", "_", 1, "advmod"),
        _Node("возвращаются", "возвращаться", "VERB", "VerbForm=Fin", -1, "root"),
        _Node("дети", "ребёнок", "NOUN", "Case=Nom", 1, "nsubj"),
        _Node(".", ".", "PUNCT", "_", 1, "punct"),
    )


def _expanded():
    src = _tree()
    return (
        _Node("Как", "как", "ADV", "_", 2, "advmod"),
        _Node("правило", "правило", "NOUN", "_", 0, "fixed"),
        src[1], replace(src[2], head=2), replace(src[3], head=2),
    )


@pytest.mark.parametrize("text", [
    "", "Кратко.", "Это так?", "Он прочёл «рассказ.", "Она (прочла] книгу.",
    "Обычно  дети приходят.", "Он сказал… — ответил врач.", "Сайт https://example.com/.",
    "Дети вернулись. Отец уехал.", "Дети\nиграли в саду.", "Дети " + "играли " * 90 + "дома.",
])
def test_preparation_can_refuse_before_loading(monkeypatch, text):
    monkeypatch.delenv("WASSERMARK_UDPIPE", raising=False)
    assert mp.phrase_edits(text) == ()


def test_model_and_language_contract(tmp_path, monkeypatch):
    monkeypatch.delenv("WASSERMARK_UDPIPE", raising=False)
    monkeypatch.delenv("WASSERMARK_PHRASES", raising=False)
    assert mp.phrase_edits("The kids came home.", "en") == ()
    with pytest.raises(ValueError):
        mp.phrase_edits("Die Kinder kamen an.", "de")
    with pytest.raises(RuntimeError, match="WASSERMARK_UDPIPE"):
        mp.phrase_edits("Дети вернулись домой.")
    with pytest.raises(FileNotFoundError, match="phrase statistics"):
        mp.phrase_edits("Дети вернулись домой.", model_dir=tmp_path)


def test_matches_whole_tokens_and_distinct_occurrences():
    lookup = mp._make_index(("как", "как правило", "право"))
    assert list(mp._hits(("как", "правило", ",", "как", "право"), lookup)) == [
        (0, 1, 0), (0, 2, 1), (3, 4, 0), (4, 5, 2),
    ]


def test_context_keeps_punctuation_and_beyond(monkeypatch):
    monkeypatch.setattr(mp, "_features", lambda w: ("T", w))
    assert mp._context(("вчера", ",", "напротив", ",", "сегодня"), 2, 3) == (
        ",,", "T", "T", "вчера", "сегодня", "T/T"
    )
    assert mp._context(("как", "обычно", ","), 0, 2) == ("B,", "B", "B", "B", "B", "B/B")


def test_statistics_gates_are_bidirectional():
    raw = _profile()["edges"][0]
    assert mp._similar(raw)
    assert not mp._similar(dict(raw, evidence=[raw["evidence"][0], dict(raw["evidence"][1], contexts=1)]))
    assert not mp._similar(dict(raw, sim=dict(raw["sim"], reciprocal=.02)))
    assert not mp._similar(dict(raw, sim=dict(raw["sim"], left=[.01, .01])))
    assert not mp._verified(dict(raw, u="якобы"))


def test_invalid_profile_cannot_inject_punctuation():
    raw = _profile()
    raw["edges"][0]["v"] = "новое. предложение"
    raw["forms"]["новое. предложение"] = raw["forms"]["обычно"]
    with pytest.raises(ValueError):
        mp._compile(raw, diagnostic=False)


def test_identity_of_external_governor():
    assert mp._anchors(_tree(), 0, 1) == mp._anchors(_expanded(), 0, 2)
    assert mp._outside(_tree(), _expanded(), 0, 1, 2)
    wrong = (*_expanded()[:3], replace(_expanded()[3], head=0), _expanded()[-1])
    assert not mp._outside(_tree(), wrong, 0, 1, 2)


def test_named_and_double_head_spans_rejected():
    named = (replace(_tree()[0], named=True), *_tree()[1:])
    assert mp._outgoing(named, 0, 1) is None
    double = (_expanded()[0], replace(_expanded()[1], head=2), *_expanded()[2:])
    assert mp._outgoing(double, 0, 2) is None


def test_numeric_and_negation_scope():
    raw = _tree()
    assert mp._safe_context(raw, 0, 1, raw[0])
    for unsafe in (replace(raw[2], word="1918-м"), replace(raw[2], word="не", feats="Polarity=Neg")):
        assert not mp._safe_context((*raw[:2], unsafe, raw[-1]), 0, 1, raw[0])


def test_complete_search_and_s96_overlap(tmp_path, monkeypatch):
    monkeypatch.delenv("WASSERMARK_PHRASES", raising=False)
    raw = _profile()
    raw["forms"] = dict(zip(("сразу", "немедленно"), raw["forms"].values()))
    raw["edges"][0].update(u="сразу", v="немедленно", multi=False, sources=2)
    profile = tmp_path / "phrase_contexts.json"
    profile.write_text(json.dumps(raw))
    source = "Сразу возвращаются дети."
    target = "Немедленно возвращаются дети."

    class Parser:
        def parse(self, words):
            return (replace(_tree()[0], word=words[0], lemma=words[0].lower()), *_tree()[1:])

    monkeypatch.setattr(mp, "_features", lambda w: ("VERB", w))
    monkeypatch.setattr(mp, "_load", lambda *args: Parser())
    monkeypatch.setattr(mp, "construction_edits", lambda *a, **k: ())
    one, = mp.phrase_edits(source, model_dir=tmp_path)
    assert isinstance(one, SyntaxEdit) and one.text == target and one.cost > 0
    assert mp.phrase_edits(target, model_dir=tmp_path)[0].text == source
    monkeypatch.setattr(mp, "construction_edits", lambda *a, **k: (one,))
    assert not mp.phrase_edits(source, model_dir=tmp_path)
    assert not mp.phrase_edits("«Сразу возвращаются дети».", model_dir=tmp_path)


def test_external_evidence_and_rank():
    raw = _profile()["edges"][0]
    assert mp._verified(raw)
    assert not mp._verified(dict(raw, sources=0))
    assert not mp._verified(dict(raw, sim=dict(raw["sim"], lw=[.95, .18])))
    # Both sides must be among each other's strongest alternatives.
    assert not mp._verified(dict(raw, ranks=[1, 4]))
    single = dict(raw, u="немедленно", v="сразу", multi=False)
    assert not mp._verified(single)
    assert mp._verified(dict(single, sources=2))
    assert not mp._verified(dict(single, sources=2, h=4))


def test_lexicalized_particle_is_evaluated_as_a_unit():
    raw = _profile()["edges"][0]
    assert mp._verified(dict(raw, u="в первую очередь", v="прежде всего"))
    assert not mp._verified(dict(raw, u="в первую очередь", v="всего"))
    assert not mp._verified(dict(raw, u="если", v="когда", multi=False, sources=2))


def test_strict_gate_rejects_standalone_function_words():
    raw = _profile()["edges"][0]
    edge = mp._Edge("в", "на", 0, 0, dict(raw, multi=False, sources=2))
    case = replace(_tree()[0], rel="case", pos="ADP")
    assert not mp._strict_shape(case, case, edge)
    # An adverb cannot be extracted from a wider expression in isolation.
    expanded = _expanded()
    assert not mp._safe_context(expanded, 0, 1, expanded[0])
    assert mp._safe_context(expanded, 0, 2, expanded[0])


def test_support_requires_both_sides_of_context():
    raw = _profile()
    bank = mp._compile(raw, diagnostic=False)
    edge = bank.edges[0][0]
    ctx = ("BW", "B", "VERB", "B", "вернуться", "B/VERB")
    assert mp._support(bank, edge, ctx)["supported"]
    assert not mp._support(bank, edge, (*ctx[:2], "NOUN.nom", *ctx[3:]))["supported"]
    assert not mp._support(bank, edge, ("B,", *ctx[1:]))["supported"]


def test_profile_path_takes_precedence_over_environment(tmp_path, monkeypatch):
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps(dict(version=mp._VERSION, forms={}, edges=[])))
    monkeypatch.setenv("WASSERMARK_PHRASES", str(tmp_path / "missing.json"))
    assert not mp.phrase_edits("Дети вернулись домой.", model_dir=tmp_path, profile_path=empty)


def test_conditional_and_degree_are_out_of_scope():
    tree = _tree()
    assert mp._verbal_scope(tree, tree[0])
    for governor in (replace(tree[1], rel="advcl"), replace(tree[1], rel="ccomp"),
                     replace(tree[1], pos="ADV")):
        assert not mp._verbal_scope((tree[0], governor, *tree[2:]), tree[0])
    assert not mp._verbal_scope((tree[0], tree[1], replace(tree[2], rel="mark"), tree[3]), tree[0])
