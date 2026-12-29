"""CPU-only profile and routing checks, with no server, models or network."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from wassermark.combined import CombinedResult
from wassermark.exercise_reader import ExerciseKey
from wassermark.live_events import EventChannel, payload_fields
from wassermark.live_mark import MarkError
from wassermark.live_studio import Studio, _parts, edit_example
from wassermark.word_payload import Pair
from wassermark.wordcode import example, words


ROOT = Path(__file__).resolve().parents[1]
LIST = (ROOT / "research/payload_wide/example.txt").read_text(encoding="utf-8")
MESSAGES = (None, b"\x00", b"\x00\x00", b"abc", b"\x00abc", b"\xff"*5,
            b"abcdef", b"\x00"*7, b"\xff"*8, "парк".encode())


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[ord(w[0]) for w in words(text)])


@pytest.fixture(scope="module")
def demo():
    return Studio(Tokenizer(), ExerciseKey.demo(2039), demo=True)


@pytest.fixture(scope="module", params=("demo", "keyfile"))
def sender(request, demo):
    if request.param == "demo":
        return demo
    # Fixed independent test material in the binary format used by the app.
    key = replace(ExerciseKey.demo(634771), order=bytes(range(32)))
    return Studio(Tokenizer(), ExerciseKey.from_bytes(key.to_bytes()))


def check(studio, profile, data, rule, **kw):
    d = studio.create(profile, data, **kw)
    assert d["detected"] and d["channel"] == "studio"
    assert d["rule"] == rule and d["rules"] == [rule]
    assert d["nominal"] == .001 and 0 < d["p"] <= .001
    assert d["reason"] == ("presence" if data is None else "payload")
    assert payload_fields(data).items() <= d.items()
    assert d["bits"] == 8*len(data or b"")
    assert d["decimal"] == (None if data is None else str(int.from_bytes(data, "big")))
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert studio.detect(d["text"]) == {k:v for k,v in d.items() if k != "text"}
    fast = studio.structural(d["text"])
    assert fast["detected"] and fast["rule"] == rule and fast["hex"] == d["hex"]
    assert fast["p"] <= fast["cost"] <= .001
    assert studio.matches(d["text"]) == (profile not in ("order", "edit", "events"))
    assert EventChannel.matches(d["text"]) == (profile == "events")
    return d["text"]


@pytest.mark.parametrize("profile,rule", [
    ("train", "examples"), ("pump", "examples"), ("heater", "examples"),
    ("story", "entities"), ("daylight", "daylight"), ("grammar", "grammar"),
])
def test_short_profiles(demo, profile, rule):
    for lang in (("ru", "en", "de") if profile == "daylight" else ("ru", "en")):
        for data in (None, b"\x00", b"\x00\x00", b"\x07\xea", b"\xff\xff"):
            check(demo, profile, data, rule, lang=lang)
    with pytest.raises(MarkError):
        demo.create(profile, b"abc")


def test_report_grammar_and_retyping(demo):
    text = demo.create("grammar", b"\x07\xea")["text"]
    assert text == "После бури рассеянный фермер нёс лёгкую коробку мимо площадки."
    assert demo.create("grammar", b"\x07\xea")["text"] == text
    for t in (text.replace("лёгкую", "тяжёлую"), "после бури фермер нес коробку мимо площадки"):
        assert demo.matches(t)
        assert demo.detect(t)["decimal"] == "2026"


@pytest.mark.parametrize("profile,rule,lang", [
    ("events", "events", "ru"), ("events", "events", "en"),
    ("picnic", "game", "en"), ("concert", "game", "en"),
])
def test_wide_profiles(demo, profile, rule, lang):
    for data in MESSAGES:
        text = check(demo, profile, data, rule, lang=lang)
        if profile == "events":
            # Event detection also works without the frame used by fast routing.
            fragment = text.split(". ", 1)[1]
            assert not EventChannel.matches(fragment)
            assert demo.structural(fragment)["hex"] == payload_fields(data)["hex"]


def test_free_order_exact_and_capacity(sender):
    assert len(LIST.splitlines()) == 14
    for data in (None, b"\x00", b"\x00\x00", b"\xff\xff"):
        text = check(sender, "order", data, "order", source=LIST)
        assert sorted(text.splitlines()) == sorted(LIST.splitlines())
    first = LIST.splitlines()
    for n,b in ((10,b"\x01"), (13,b"\x00\xff")):
        out = sender.create("order", b, source="\n".join(first[:n]))
        assert out["detected"] and out["hex"] == b.hex()
    for lines, data in ((first[:9],None), (first[:12],b"\x00\x01"), (first,b"abc"),
                        (first+[first[0].upper()],None), (first+["123"],None),
                        (first*2,None)):
        with pytest.raises(MarkError):
            sender.create("order", data, source="\n".join(lines))


def test_edit_example_and_rewording(sender):
    source = edit_example()
    assert all("[" in row for row in source.splitlines())
    for data in MESSAGES:
        text = check(sender, "edit", data, "editorial", source=source)
        assert not set("[]|") & set(text)
        assert len(text.splitlines()) == 1
        changed = "Посмотрим на цвет неба." + text.partition(".")[2]
        assert sender.detect(changed)["detected"]
        assert sender.detect(changed)["hex"] == payload_fields(data)["hex"]


def test_edit_json_and_punctuation(demo):
    assert _parts('Мы [слышим|слушаем] [звуки|музыку].') == [
        ["Мы", Pair("слышим", "слушаем"), Pair("звуки.", "музыку.")]]
    source = (ROOT / "research/word_payload/sky.json").read_text(encoding="utf-8")
    check(demo, "edit", "парк".encode(), "editorial", source=source)


@pytest.mark.parametrize("bad", [
    "", "обычный текст", "Название [темы]", "[первое|]", "a[b|c]", "a [b|c]d",
    "[[[]]]", "[[false]]", "[[", "[a|b|c].", "В [первой|иной] строке. И ещё одна.",
    r'[[["x","\ud800"]]]', r'[[["x","y\n"]]]',
    "[a|b]\n[c|d].", "[a|b].\n"*33, "[a|b] "*513, "Короткое [слово|сообщение].",
])
def test_edit_abstains(demo, bad):
    with pytest.raises(MarkError):
        demo.create("edit", None, source=bad)


def test_wrong_profile_and_width(demo):
    for profile,raw,lang in (("new",None,"ru"),("concert",None,"ru"),("grammar",None,"fr"),
                             ("train",b"123","en"),("events",b"","ru"),("edit",b"123456789","ru"),
                             ("pump",False,"ru"),("daylight","OK","de")):
        with pytest.raises(MarkError):
            demo.create(profile,raw,lang=lang)
    with pytest.raises(MarkError):
        demo.create("story",b"Z",source="Нельзя изменить заказ, о котором рассказал покупатель.")


def test_self_check_rejects_a_match_with_wrong_width_or_route(monkeypatch, demo):
    for bits,number,route in ((8,0,"examples"), (16,1,"examples"), (16,0,"prose")):
        other = CombinedResult(True,bits,number,.0002,"payload",(route,))
        monkeypatch.setattr(demo._reader,"detect",lambda *a,**kw: other)
        with pytest.raises(MarkError):
            demo.create("pump",b"\x00\x00")
    monkeypatch.setattr(demo._reader.grammar,"write",lambda *a,**kw: None)
    with pytest.raises(MarkError):
        demo.create("grammar",None)


def test_structure_never_calls_prose_and_charges_negative_results(monkeypatch,demo):
    def unused(*args,**kwargs):
        raise AssertionError("structural route must not use a prose tokenizer")

    monkeypatch.setattr(demo._reader.prose, "detect", unused)
    assert demo.structural("Простое предложение.") is None
    for t in (LIST, example()[0], "Текст на одной строке. "*12):
        assert not demo.matches(t)
        assert not EventChannel.matches(t)
        fast = demo.structural(t)
        if fast is not None:
            assert not fast["detected"] and 0 < fast["cost"] <= .001
    fast = demo.structural(LIST)
    assert fast and not fast["detected"]
    assert fast["p"] == 1. and fast["decimal"] is None


def test_abstain_without_searching_other_keys(demo):
    assert not demo.detect("Только строка.",.01)["detected"]
    assert demo.detect("Только строка.",.01)["nominal"] == .01
    for text in ("", " ", "я"*24_001, "owl Max "*2_900):
        for fn in (demo.detect, demo.structural, demo.matches):
            with pytest.raises(MarkError):
                fn(text)
    for fn in (demo.detect, demo.structural):
        with pytest.raises(MarkError):
            fn("Текст", alpha=.1)


def test_price_independent_of_key_and_outcome(demo):
    other = Studio(Tokenizer(), ExerciseKey.demo(32779))
    for profile, source in (("train", ""), ("story", ""), ("order", LIST),
                            ("edit", edit_example()), ("grammar", "")):
        text = demo.create(profile, b"\x07\xea", source=source)["text"]
        win, miss = demo.structural(text), other.structural(text)
        assert win["detected"] and not miss["detected"]
        assert win["cost"] == miss["cost"] > 0


def test_fixed_input_grammar_budget_is_capped(demo):
    text = "после бури фермер нес коробку мимо площадки"
    z = demo.structural(text, .001)
    assert z["detected"] and z["p"] <= z["cost"] <= .001
    assert demo.structural(text, .01)["cost"] >= z["cost"]
