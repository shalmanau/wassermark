"""Reproduce the published archive with the live reader, without fetching a model."""
from collections import Counter
import json
import os
from pathlib import Path
import re

import pytest

from wassermark import live_archive
from wassermark.live_archive import Archive
from wassermark.live_mark import MarkError
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words

RESEARCH = Path(__file__).resolve().parents[1] / "research"


@pytest.fixture(scope="module")
def archive():
    name = os.environ.get("WM_TOKENIZER")
    if not name or not Path(name).is_file():
        pytest.skip("Set WM_TOKENIZER to the pinned Qwen3 tokenizer.json")
    return Archive(vocabulary(name))


def test_tasks_and_prefixes_without_model_or_network():
    archive = Archive(None)
    tasks = archive.examples()
    assert len({t["id"] for t in tasks}) == len(tasks) == 72
    counts = Counter((t["lang"], t["model"], t["arm"]) for t in tasks)
    assert counts == {(lang, model, arm): 12 for lang,model in
                      (("ru","ar4"),("en","ar7"),("en","fast7")) for arm in ("plain","tracks")}
    changes = saved = 0
    for spec in tasks:
        assert set(spec) == {"id", "lang", "question", "arm", "model"}
        name = spec["id"]
        assert re.fullmatch(r"[a-z0-9-]{1,28}", name)
        item = archive.load(name)
        assert spec.items() <= item.items() and item["text"] and item["question"]
        expected = {*spec, "text"}
        if item["lang"] == "en" and item["arm"] == "tracks":
            expected.update(("stop43","stop45","saved_tokens"))
            assert item["text"].startswith(item["stop43"])
            assert item["stop43"].startswith(item["stop45"])
            changes += item["stop43"] != item["stop45"]
            saved += item["saved_tokens"]
        assert set(item) == expected
        item["text"] = ""
        assert archive.load(name)["text"]
    assert (changes, saved) == (16, 1720)
    tasks[0].clear()
    assert archive.examples()[0]


def test_requests_are_bounded_before_accessing_a_reader():
    archive = Archive(None)
    for bad in (None, [], "../results.json", "", "ru-ar7-01-plain", "ru-ar4-13-tracks"):
        with pytest.raises(MarkError):
            archive.load(bad)
        with pytest.raises(MarkError):
            archive.detect(bad, "text")
    name = "ru-ar4-01-tracks"
    for text in ("я " * 601, "x" * 24_001, None):
        with pytest.raises(MarkError):
            archive.detect(name, text)
    for alpha in (0, 1, None, "1%"):
        with pytest.raises(MarkError):
            archive.detect(name, "text", alpha=alpha)


def test_only_submitted_text_is_read(archive, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Detector cannot use originals or generated IDs")

    monkeypatch.setattr(live_archive, "_answers", forbidden)
    monkeypatch.setattr(archive, "load", forbidden)
    submitted = "Лёгкое предложение о том, почему у дерева короткая тень."
    # These three public choices use the same key. Changing model or
    # condition within the English question cannot change the decision.
    clean = archive.detect("en-ar7-01-plain", submitted)
    assert clean == archive.detect("en-fast7-01-tracks", submitted)
    assert clean == archive.detect("en-ar7-01-tracks", submitted.lower().replace("ё","е"))
    assert clean["count"] == len(words(submitted))
    assert "positions" not in clean and "text" not in clean
    small = archive.detect("en-ar7-01-tracks", "hello", detailed=True)
    assert small["p"] == 1 and not small["detected"]
    assert len(small["positions"]["insertion"]) == 2
    assert archive.detect("ru-ar4-01-tracks","я " * 600)["count"] == 600


def test_all_originals_and_detailed_track_profiles(archive):
    checked = 0
    for study,lang in (("word_boundary","ru"),("word_boundary_en","en")):
        expected = json.loads((RESEARCH/study/"results.json").read_bytes())["records"]
        for r in expected:
            if r["arm"] not in ("plain","tracks"):
                continue
            model = "ar4" if lang == "ru" else r["model"] + "7"
            name = f'{lang}-{model}-{r["source"]+1:02d}-{r["arm"]}'
            text = archive.load(name)["text"]
            detailed = r["arm"] == "tracks"
            verdict = archive.detect(name, text, detailed=detailed)
            assert json.loads(json.dumps(verdict, allow_nan=False)) == verdict
            expected_scores = r["scores"]["rim1"]
            assert verdict["channel"] == "experiment" and verdict["profile"] == "rim"
            assert verdict["number"] is None and verdict["bits"] == 0
            assert verdict["count"] == r["words"]
            assert verdict["nominal"] == .01
            cert = verdict["certificate"]
            assert verdict["p"] == cert["clean"] == expected_scores["clean"]
            assert cert["worst"] == expected_scores["worst"]
            assert cert["certified"] == (cert["worst"] <= .01)
            assert verdict["detected"] == (verdict["p"] <= .01)
            if detailed:
                pos = verdict["positions"]
                assert pos["words"] == words(text)
                assert pos["lower"] == expected_scores["witness"]
                assert pos["upper"] == expected_scores["tight"] <= cert["worst"]
                assert pos["certified"] == (pos["upper"] <= .01)
                for action in ("substitution", "insertion", "deletion"):
                    sites = pos[action]
                    assert len(sites) == r["words"] + (action == "insertion")
                    for j,site in enumerate(sites):
                        assert j == site["index"]
                        assert verdict["p"] <= site["lower"] <= site["upper"] <= pos["upper"]
                        state = ("failure" if site["lower"]>.01 else "protected"
                                 if site["upper"]<=.01 else "unknown")
                        assert site["state"] == state
            checked += 1
    assert checked == 72


def test_stops_are_independently_recomputed(archive):
    rows = json.loads((RESEARCH / "stop_prefix/results.json").read_bytes())["rows"]
    assert len(rows) == 24
    for r in rows:
        name = f'en-{r["model"]}7-{r["question"]:02d}-tracks'
        item = archive.load(name)
        for stage, key in (("before", "stop43"), ("after", "stop45")):
            result = archive.detect(name, item[key], alpha=.001)
            assert result["p"] == r[stage]["clean"] == result["certificate"]["clean"]
            assert result["certificate"]["worst"] == r[stage]["worst"]
            assert result["certificate"]["certified"] == (r[stage]["worst"] <= .001)
            assert result["detected"] == (r[stage]["clean"] <= .001)


def test_s44_revisions_and_isolated_changes_are_display_only():
    archive = Archive(None)
    cases = [archive.showcase(e["id"]) for e in archive.examples() if e["lang"] == "ru"]
    assert len(cases) == 24 and all(e["edited"] for e in cases)
    assert sum(len(e["changes"]) for e in cases) == 16
    for case in cases:
        for change in case["changes"]:
            assert change["old"] in case["text"] and change["new"] in change["text"]
            assert sum(a != b for a, b in zip(words(case["text"]), words(change["text"]), strict=True)) == 1
