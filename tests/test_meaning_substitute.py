"""Public unit tests use tiny synthetic profiles only. Full trials are separate."""

from __future__ import annotations

from functools import lru_cache
import gzip
import json
from types import SimpleNamespace

import pytest

from wassermark.meaning_substitute import (
    _Edge,
    _Option,
    _guard,
    _context,
    _load,
    _local,
    _evidence,
    _trees,
    _register,
    _shapes,
    _tag,
    _options,
    edits,
    FILE,
)


@pytest.fixture()
def graph():
    pm = pytest.importorskip("pymorphy3")
    morph = pm.MorphAnalyzer()
    return SimpleNamespace(parse=lru_cache(maxsize=256)(morph.parse), m=morph)


def _op(old, new, left="", right=""):
    edge = _Edge(tuple(old.lower().split()), new.lower(), 2, 1.4, 8, 0.95, "P")
    return _Option(
        0, len(old), old, new, edge, None, tuple(left.split()), tuple(right.split())
    )


def test_absent_assets_are_a_no_op(tmp_path):
    assert edits("Любой короткий текст.", tmp_path) == []


def test_tree_traversal_is_data_only():
    pytest.importorskip("numpy")
    model = {"bias": 0.0, "trees": [[[0, 0.5, 1, 2], [-1.0], [1.0]]]}
    assert _trees([0.3], model) < 0.5
    assert _trees([0.5], model) < 0.5
    assert _trees([0.6], model) > 0.5


def test_smoothing_uses_both_directions():
    a = _op("сначала", "вначале")
    b = _op("вначале", "сначала")
    obs = {("вначале", "сначала"): (4, 4)}
    assert _evidence(a, {}) == [0.0] * 8
    assert _evidence(a, obs)[2] == _evidence(b, obs)[2] > 0
    assert _evidence(a, obs)[0] < _evidence(b, obs)[0]


def test_numerals_and_punctuation_have_distinct_shapes(graph):
    assert (
        len(set(_tag(w, graph.parse) for w in [",", ".", "1374", "74", "городе"])) == 5
    )
    assert _register(_op("затем", "потом"), graph, {}) == _register(
        _op("потом", "затем"), graph, {}
    )
    assert _shapes(1, 2, 3, 4) != _shapes(1, 2, 4, 3)


@pytest.mark.parametrize(
    "trial",
    [
        _op("во время", "в ходе", "и", "него"),
        _op("около", "примерно", "родился", "1374 года"),
        _op("примерно", "около", "", "в середине"),
        _op("поэтому", "так что", "и", "человек"),
        _op("но", "однако", "не только он ,", "и она"),
        _op("смерть", "кончина", "за", "брата"),
        _op("затем", "а потом", "а", "начал"),
    ],
)
def test_local_conflicts_reject(trial, graph):
    assert not _guard(trial, graph)


def test_scored_surface_edits_have_exact_offsets_and_protect_quotations(
    graph, tmp_path
):
    s = "Затем он закрыл окно. «Затем он ушёл». (Затем он вернулся.)"
    model = SimpleNamespace(graph=graph)
    asset = {
        "version": 1,
        "prior": [["P", "затем", "потом", 2, 1.5, 50, 0.92]],
        "profile": [[""], [0], [{}]],
    }

    def dump():
        (tmp_path / FILE).write_bytes(gzip.compress(json.dumps(asset).encode()))
        _load.cache_clear()

    dump()
    bank = _load(tmp_path)
    options = list(_options(s, bank, graph))
    assert len(options) == 1
    o = options[0]
    assert s[o.start : o.end] == "Затем" and o.new == "Потом"
    width = 2 + len(_local(o, _context(bank, o), graph)) + len(_evidence(o, {}))
    asset["fast"] = {"counts": [], "coef": [0.0] * width, "bias": 20.0}
    dump()
    result = edits(s, tmp_path, models=model)
    assert len(result) == 1
    first = result[0]
    assert s[: first.start] + first.text + s[first.end :] == "Потом" + s[len("Затем") :]
    assert graph.parse.cache_info().currsize == 0
    asset["fast"]["bias"] = -20.0
    dump()
    assert edits(s, tmp_path, models=model) == []
    _load.cache_clear()


@pytest.mark.parametrize(
    "trial",
    [
        _op("около", "примерно", "пришли", "полуночи"),
        _op("около", "примерно", "ждали", "часа"),
        _op("около", "примерно", "прошло", "двух часов"),
        _op("примерно", "около", "ждали", "3 часа"),
        _op("около", "примерно", "потеряли", "4 часов"),
        _op("около", "примерно", "потеряли", "21 часа"),
        _op("около", "примерно", "ждали", "23 часов"),
        _op("около", "примерно", "шли", "5 , 7 километра"),
    ],
)
def test_preposition_and_adverb_cannot_share_oblique_nouns(graph, trial):
    from wassermark.meaning_substitute import _compatible

    assert not _compatible(SimpleNamespace(frames=None), trial, graph)


@pytest.mark.parametrize("size", ["5", "12", "14", "30", "116"])
def test_numerals_which_take_same_plural_case(graph, size):
    from wassermark.meaning_substitute import _compatible

    assert _compatible(
        SimpleNamespace(frames=None),
        _op("около", "примерно", "ждали", size + " минут"),
        graph,
    )


@pytest.mark.parametrize(
    "trial",
    [
        _op("в основном", "главным образом", "место", "составе команды"),
        _op("в основном", "преимущественно", "место", "стартовом составе команды"),
        _op("преимущественно", "в основном", "думали", "направлении"),
        _op("включая", "в том числе и", "игра ,", "объекты и боевую анимацию"),
        _op("в том числе", "включая", "изделия ,", "деревянная кружка"),
        _op("в течение", "на протяжении", "где", "года поставил дом"),
        _op("в течение", "на протяжении", "поставил дом", "года ."),
        _op("на протяжении", "в течение", "дом", "года ."),
    ],
)
def test_prepositional_complements_need_consistent_case_and_aspect(graph, trial):
    from wassermark.meaning_substitute import _compatible

    assert not _compatible(SimpleNamespace(frames=None), trial, graph)


@pytest.mark.parametrize(
    "trial",
    [
        _op("в основном", "главным образом", "команда", "играла на поле"),
        _op("в течение", "на протяжении", "где", "года строил дом"),
        _op("в течение", "на протяжении", "строили дом", "года ."),
    ],
)
def test_adverbial_and_durative_contexts(graph, trial):
    from wassermark.meaning_substitute import _compatible

    assert _compatible(SimpleNamespace(frames=None), trial, graph)


@pytest.mark.parametrize(
    "trial",
    [
        _op("безусловные", "безоговорочные", "условные и", "переходы"),
        _op("во время", "в период", "", "взрыва"),
        _op("понятиями", "категориями", "называются", "метаязыка"),
    ],
)
def test_preserve_low_evidence_terms_and_unattested_combinations(graph, trial):
    from wassermark.meaning_substitute import _attested

    bank = SimpleNamespace(frames=True, idx={}, evidence={})
    assert not _attested(bank, trial, graph)


def test_allow_familiar_context_for_high_evidence_pair(graph):
    from wassermark.meaning_substitute import _attested

    a = _op("различные", "разные", "перечислены", "методы")
    bank = SimpleNamespace(
        frames=True, idx={}, evidence={("разные", "различные"): (21, 22)}
    )
    assert _attested(bank, a, graph)
