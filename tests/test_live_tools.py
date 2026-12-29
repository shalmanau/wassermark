"""Auto routing with public fixtures. No server, model files or persisted keys."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("pydantic", minversion="2")

from wassermark import live_events, live_tools
from wassermark.exercise_reader import ExerciseKey
from wassermark.joint import JointReader
from wassermark.live_mark import ListChannel, MarkError, canonical_item
from wassermark.live_tools import Detect, LiveTools, limit
from wassermark.local_race import LocalRace
from wassermark.projected_race import ProjectedRace
from wassermark.robust_words import ALPHA as EDIT_ALPHA, SIZE, RobustWords
from wassermark.wordcode import example, words


class Tokenizer:
    def encode(self, text, **_):
        return SimpleNamespace(ids=[ord(w[0]) for w in words(text)])


@pytest.fixture(scope="module")
def tools():
    # Keep both real R10c readers. Replace only the on-disk key, the model
    # dependent readers and the archive, which auto must never search.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(live_events, "load_studio_key", lambda _: ExerciseKey.demo(2077))
        patch.setattr(live_tools, "Experimental", lambda *_: None)
        patch.setattr(live_tools, "Archive", lambda _: None)
        return LiveTools(Tokenizer(), None)


@pytest.mark.parametrize("profile", ["train", "daylight", "story", "events"])
def test_bullets_with_one_unrelated_exercise_still_reach_list_reader(tools, profile):
    task = tools.public.create(profile, b"\x07")["text"]
    items = ["Луна вращается вокруг Земли.", "У Сатурна есть кольца.",
             "У Венеры нет спутников.", "Марс называют Красной планетой.",
             "Прямой угол равен девяноста градусам.", "У ромба равные стороны.",
             "В одном километре тысяча метров.", task]
    vectors = dict(zip(map(canonical_item, items), np.eye(8), strict=True))
    reader = ListChannel(SimpleNamespace(encode=vectors.__getitem__),
                         np.random.default_rng(42).standard_normal((17, 6, 8)), words_only=True)
    text, _ = reader.mark(items, number=7)
    assert tools.events.matches(text) or tools.studio.matches(text)
    trial = tools.studio.structural(text)
    assert not trial["detected"] and trial["cost"] > 0
    out = tools.detect(SimpleNamespace(semantic=lambda: reader), Detect(text=text))
    assert out["detected"] and out["channel"] == "semantic" and out["number"] == 7
    assert out["alpha"] == pytest.approx(.01 - trial["cost"])


def test_long_text_keeps_one_word_correction_despite_structure_price(tools):
    rng = np.random.default_rng(42)
    tok = Tokenizer()
    editor = RobustWords(rng.bytes(32), int(rng.integers(SIZE)))
    prose = JointReader(editor, ProjectedRace(tok, rng.bytes(32)), ProjectedRace(tok, rng.bytes(32)),
                        LocalRace(tok, rng.bytes(32)), LocalRace(tok, rng.bytes(32)))
    body, slots = example()
    marked, _ = editor.mark(body + " Мы видим небо." * 204, slots, number=5)
    changed = marked.replace("Мы видим небо.", "Мы наблюдаем небо.", 1)
    assert len(words(changed)) > 600 and changed != marked
    assert tools.studio.structural(changed)["cost"] > 0
    # Using only the reweighted JointReader here would lose the correction.
    assert prose.detect(changed)["rule_p"] == pytest.approx(.01)
    out = tools.detect(SimpleNamespace(prose=prose), Detect(text=changed))
    assert out["detected"] and out["number"] == 5 and out["rule"] == "robust_words"
    assert not out["exact"] and out["p"] == EDIT_ALPHA


@pytest.mark.parametrize("profile", ["train", "events"])
def test_public_example_requires_explicit_demo_reader(tools, profile, monkeypatch):
    text = tools.public.create(profile, b"\x00\x07")["text"]
    explicit = tools.detect(None, Detect(text=text, kind="demo"))
    assert explicit["detected"] and explicit["hex"] == "0007"
    monkeypatch.setattr(tools, "public", Mock(wraps=tools.public))
    monkeypatch.setattr(tools, "archive", Mock())
    auto = tools.detect(None, Detect(text=text))
    assert not auto["detected"] and auto["hex"] is None
    assert not tools.public.mock_calls and not tools.archive.mock_calls


def _route(*, experimental=None, conflict=False, prose_cost=0.):
    """Supply controlled scores to the actual automatic decision rule."""
    tools = LiveTools.__new__(LiveTools)
    tools.events = SimpleNamespace(matches=lambda _: False)
    tools.paragraph = SimpleNamespace(cost=lambda _: prose_cost, detect=lambda _: dict(detected=False))
    trial = dict(detected=False, channel="studio", cost=.0006,
                 reason="conflict" if conflict else "outside")
    tools.studio = SimpleNamespace(matches=lambda _: False, structural=lambda _: trial)
    levels = {}

    def detect(profile, text, alpha):
        levels[profile] = alpha
        bits, number = (experimental or {}).get(profile, (0, None))
        hit = profile in (experimental or {})
        return dict(channel="experiment", profile=profile, bits=bits, number=number,
                    nominal=alpha, detected=hit, p=alpha/2 if hit else 1.)

    tools.experiment = SimpleNamespace(detect=detect)
    # This score fits the unadjusted 1% threshold, but not the remaining half.
    old = dict(channel="tokens", detected=True, p=.004, number=1)
    service = SimpleNamespace(prose=SimpleNamespace(
        editor=SimpleNamespace(detect=lambda _: dict(detected=False)), detect=lambda _: old))
    out = tools.detect(service, Detect(text="Небольшой абзац из восьми слов для проверки распределения порогов."))
    return out, levels


def test_missed_structural_and_editor_tests_are_charged_before_split():
    out, levels = _route()
    remaining = .01 - .0006 - EDIT_ALPHA
    assert not out["detected"] and out["number"] is None
    assert out["alpha"] == pytest.approx(remaining / 2)
    assert levels == pytest.approx(dict(rim=remaining/4, heads=remaining/8, local=remaining/8))
    assert out["alpha"] + sum(levels.values()) + .0006 + EDIT_ALPHA == pytest.approx(.01)


def test_missed_paragraph_is_also_charged_before_split():
    out, levels = _route(prose_cost=.001)
    assert not out["detected"]
    assert out["alpha"] + sum(levels.values()) + .0016 + EDIT_ALPHA == pytest.approx(.01)


def test_structure_conflict_stops_before_other_readers():
    out, levels = _route(conflict=True)
    assert not levels and not out["detected"] and out["reason"] == "conflict"


@pytest.mark.parametrize("second", [(8, 1), (16, 0), (0, None)])
def test_payload_disagreement_includes_width_and_presence(second):
    out, _ = _route(experimental={"local": (8, 0), "heads": second})
    assert not out["detected"] and out["reason"] == "conflict" and out.get("number") is None


def test_two_agreeing_readers_preserve_zero():
    out, _ = _route(experimental={"local": (8, 0), "heads": (8, 0)})
    assert out["detected"] and (out["bits"], out["number"]) == (8, 0)


def test_presence_does_not_authorise_number_above_its_own_threshold():
    hit = dict(detected=True, number=0, p=.0003, rule_p=.01)
    limited = limit(hit, .001)
    assert limited["detected"] and limited["ambiguous"] and limited["number"] is None
    assert limit(hit, .01)["number"] == 0


def test_auto_does_not_silently_change_the_requested_level(tools):
    with pytest.raises(MarkError):
        tools.detect(None, Detect(text="Уровень ниже общего.", alpha=.001))
