"""Small synthetic invariants. No article, editor bundle or network required."""

from __future__ import annotations

from dataclasses import asdict, replace

from wassermark.meaning_syntax import _Node
from wassermark.meaning_text import Edit

from research.growth207.compare import bootstrap, process_texts
from research.growth207.generator import allow_slot, Models, sequential
from research.growth207.novel import novel
from research.growth207.panel import build
from research.growth207.pilot import Slot
from research.growth207.verbs import same_links, Variant


def edit(text, source, target):
    i = text.index(source)
    return Edit(i, i + len(source), target, 1.0, "growth-test")


def test_novel_rejects_normalized_multiple_choice_paths():
    s = "В городе сегодня быстро закрыли школы."
    bank = [edit(s, "быстро", "оперативно"), edit(s, "школы", "библиотеки")]
    old = edit(s, "быстро закрыли школы", "оперативно закрыли библиотеки")
    fresh = edit(s, "быстро закрыли школы", "сразу закрыли школы")
    same_fresh = edit(s, "быстро", "сразу")
    options = list(novel(s, bank, [old, fresh, same_fresh]))
    assert len(options) == 1
    assert options[0].text in ("сразу", "сразу закрыли школы")


def test_novel_rejects_only_reachable_paths():
    s = "В городе сегодня быстро закрыли школы."
    bank = [edit(s, "быстро", "оперативно"), edit(s, "закрыли", "открыли")]
    combined = edit(s, "быстро закрыли", "оперативно открыли")
    # Adjacent changed edge words share one boundary and conflict.
    assert len(list(novel(s, bank, [combined]))) == 1
    assert not list(novel(s, bank + [combined], [combined]))


def test_sequential_is_not_a_license_to_change_a_question():
    tags = "VerbForm=Fin|Tense=Past"
    t = (
        _Node("Он", "он", "PRON", "Case=Nom", 1, "nsubj"),
        _Node("прочитал", "прочитать", "VERB", tags, -1, "root"),
        _Node("письмо", "письмо", "NOUN", "Case=Acc", 1, "obj"),
        _Node(",", ",", "PUNCT", "", 6, "punct"),
        _Node("после", "после", "ADP", "", 5, "case"),
        _Node("чего", "что", "PRON", "Case=Gen", 6, "obl"),
        _Node("ушёл", "уйти", "VERB", tags, 1, "parataxis"),
    )
    w = tuple(z.word.lower() for z in t)
    slot = Slot(4, 6, "а затем", "sequence_clause", 3, (20, 4), (0, 0))
    assert sequential(t, w, slot)
    question = (t[0], replace(t[1], lemma="спросить"), *t[2:])
    assert not sequential(question, w, slot)
    assert not sequential(t[:-1] + (replace(t[-1], rel="ccomp"),), w, slot)


def test_no_implicit_past_for_an_agent_or_role():
    t = (
        _Node("Он", "он", "PRON", "Case=Nom", 2, "nsubj:pass"),
        _Node("был", "быть", "AUX", "Tense=Past", 2, "aux:pass"),
        _Node("назначен", "назначить", "VERB", "Variant=Short", -1, "root"),
        _Node("начальником", "начальник", "NOUN", "Case=Ins|Animacy=Anim", 2, "obl"),
        _Node(".", ".", "PUNCT", "", 2, "punct"),
    )
    w = tuple(z.word.lower() for z in t)
    slot = Slot(1, 3, "назначен", "drop-aux", 5, (10, 4), (10, 4))
    profile = Models({}, {}, {}, {"назначить": [100, 100, 10, 10]})
    assert not allow_slot(t, w, slot, profile, None)


def test_relative_projection_checks_unchanged_dependencies():
    h = _Node("птица", "птица", "NOUN", "Case=Nom", -1, "root")
    tail = _Node("утром", "утром", "ADV", "", 2, "advmod")
    source = (
        h, _Node(",", ",", "PUNCT", "", 2, "punct"),
        _Node("прилетевшая", "прилететь", "VERB", "VerbForm=Part", 0, "acl"), tail,
    )
    target = (
        h, replace(source[1], head=3), _Node("которая", "который", "PRON", "", 3, "nsubj"),
        _Node("прилетела", "прилететь", "VERB", "VerbForm=Fin", 0, "acl:relcl"),
        replace(tail, head=3),
    )
    first = Variant(2, 3, 2, ("которая", "прилетела"), "finite")
    second = Variant(2, 4, 3, ("прилетевшая",), "participle")
    assert same_links(source, target, first, second)
    changed = target[:-1] + (replace(tail, head=0),)
    assert not same_links(source, changed, first, second)


def test_panel_one_per_anchor_and_correct_side():
    s = "Письмо пришло во вторник."
    opts = [edit(s, "пришло", "поступило"), edit(s, "пришло", "прибыло")]
    data = [dict(text=s, extra=list(map(asdict, opts))) for _ in range(90)]
    panel, key = build(data)
    assert (panel, key) == build(data)
    assert len(panel) == len({row["doc"] for row in key}) == 80
    assert {row["dest"] for row in key} == {"A", "B"}
    for record, decoded in zip(panel, key, strict=True):
        assert record[decoded["dest"]] == opts[decoded["choice"]].text
        assert "doc" not in record and "dest" not in record


def test_bootstrap_retains_failures_and_is_deterministic():
    assert bootstrap([0, 0, 0]) == dict(mean=[0, 0], median=[0, 0])
    assert bootstrap([0, -1, 1, 0]) == bootstrap([0, -1, 1, 0])


def test_copy_reader_takes_only_json_strings():
    out = process_texts(["", "Текст без передачи."])
    assert [r["status"] for r in out] == ["empty", "empty"]
