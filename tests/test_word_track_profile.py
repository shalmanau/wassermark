from itertools import product
import os
from pathlib import Path

import numpy as np
import pytest

from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.word_track_profile import KINDS, PROBES, Site, profile
from wassermark.wordcode import words


@pytest.fixture(scope="module")
def race():
    name = os.environ.get("WM_TOKENIZER")
    if not name or not Path(name).exists():
        pytest.skip("Set WM_TOKENIZER to the pinned Qwen vocabulary")
    from wassermark.prose_generate import vocabulary
    return TrackRace(vocabulary(name), np.random.default_rng([8, 636889]).bytes(32))


def test_states():
    assert Site(0, .001, .01).state(.01) == "protected"
    assert Site(0, .001, .01).state(.001) == "unknown"
    assert Site(0, .0011, .01).state(.001) == "failure"
    with pytest.raises(ValueError):
        Site(0, .001, .01).state(0.)


def brute(reader, seq, kind, i, probes):
    if kind == "deletion":
        yield reader.detect(" ".join(seq[:i] + seq[i+1:]))
        return
    for word in probes:
        edited = seq[:i] + [word] + seq[i + (kind == "substitution"):]
        yield reader.detect(" ".join(edited))


@pytest.mark.parametrize("mode,scale", list(product(("rim1", "rim3", "first1", "first3"), (1, 3))))
def test_profile_by_direct_retokenization(race, mode, scale):
    reader = TrackReader(race, mode=mode, scale=scale)
    examples = ("", "Hello", "мы шли по полю а поле было",
                "a an a the a an a a",
                "мы шли по полю а поле было в тумане",
                "myЁЖ cosmic космонавт на Moon энциклопедия ананасы a и а алфавит")
    for i, text in enumerate(examples):
        seq = words(text)
        extra = ("переподписывание", "a" * 23) if i == 4 else ()
        probes = set((*seq, *PROBES, *extra))
        q = profile(reader, text, extra=extra, verify=True)
        old = reader.certify(text)
        assert q.count == len(seq)
        assert q.clean == reader.detect(text) == old.clean
        assert q.clean <= q.lower <= q.upper <= old.worst
        for kind in KINDS:
            sites = getattr(q, kind)
            assert len(sites) == len(seq) + (kind == "insertion")
            assert q.interval(kind)[1] <= getattr(old, kind)
            for index, site in enumerate(sites):
                assert site.index == index
                expected = max(q.clean, *brute(reader, seq, kind, index, probes))
                assert expected == site.lower <= site.upper
                if kind == "deletion" or index == 0:
                    assert site.lower == site.upper


def test_long_and_mixed(race):
    reader = TrackReader(race)
    text = "ЛЁД-лёд, рядом со льдом. Snow снег лёдAB air and"
    a = profile(reader, text)
    b = profile(reader, text, extra=("переподписывание" * 2048, "clock" * 4096), verify=True)
    for kind in KINDS:
        for x, y in zip(getattr(a, kind), getattr(b, kind), strict=True):
            assert x.upper == y.upper and x.lower <= y.lower
    assert a == profile(reader, " ".join(words(text)))
    with pytest.raises(ValueError):
        profile(reader, text, extra=[""])
    with pytest.raises(ValueError):
        profile(reader, text, extra=["аb"])
    with pytest.raises(ValueError):
        b.interval("removed")


def test_last_branch(race):
    from research.word_tracks.attain_last import additional, attain_last, suffixes

    x = "Там летали похожие на птиц звуки из леса и люди смотрели"
    assert len(additional()) == 1024
    assert {len(s) for group in suffixes().values() for s in group} == {160}
    large = TrackReader(race)
    with pytest.raises(ValueError):
        attain_last(large, x, profile(large, x))
    for scale in (1, 3):
        reader = TrackReader(race, mode="rim1", scale=scale)
        for text in (x, "У ёжа есть ежонок и много малышей в лесу",
                     "heat travels to the sides of the metal plate",
                     "а а а а а а а а а а", "слишком короткий текст"):
            band = profile(reader, text, verify=True)
            lo, counts = attain_last(reader, text, band)
            assert band.lower <= lo <= band.upper
            assert counts["equal"] == (lo == band.upper)
            if text == x:
                assert counts["words"] > 0 and band.lower < lo == band.upper


def test_cli(monkeypatch, race, capsys, tmp_path):
    import json
    from research.word_tracks import profile_cli
    x = "Солнечные лучи в воде меняют направление движения на границе"
    path = tmp_path / "input.txt"
    path.write_text(x, encoding="utf-8")
    monkeypatch.setattr(profile_cli, "vocabulary", lambda _: race.tok)
    args = ["input.json", "--file", str(path), "--seed", "636889", "--replace", "3"]
    profile_cli.main(args + ["воздухе", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["changed"]["p"] == TrackReader(race).detect(x.replace("воде", "воздухе"))
    assert data["changed"]["p"] <= data["upper"]
    assert data["profile"]["count"] == len(words(x))
    with pytest.raises(SystemExit):
        profile_cli.main(args + ["аb"])

@pytest.mark.parametrize("lang,model,index,arm,edit", [
    ("en", "ar", 1, "tracks", (4, "quicker")),
    ("en", "ar", 1, "plain", None),
    ("en", "fast", 8, "tracks", (106, "equivalent")),
    ("ru", "ar", 1, "tracks", (1, "размешивании")),
])
def test_s36_public_replay(race, capsys, monkeypatch, lang, model, index, arm, edit):
    import json
    from research.word_tracks import profile_cli

    monkeypatch.setattr(profile_cli, "vocabulary", lambda _: race.tok)
    args = ["input.json", "--s36", lang, model, str(index), "--json"]
    if edit:
        args += ["--replace", str(edit[0]), edit[1]]
    if arm == "plain":
        args += ["--plain"]
    profile_cli.main(args)
    d = json.loads(capsys.readouterr().out)
    folder = "word_boundary_en" if lang == "en" else "word_boundary"
    root = Path(__file__).resolve().parents[1] / "research" / folder
    rows = json.loads((root / "results.json").read_bytes())["records"]
    row, = (r for r in rows if (r["source"], r["model"], r["arm"]) == (index, model, arm))
    score = row["scores"]["rim1"]
    assert d["mode"] == "rim1" and d["seed"] == row["key"]
    assert d["profile"]["clean"] == pytest.approx(score["clean"], rel=1e-8, abs=1e-15)
    assert d["upper"] <= score["worst"] + 1e-12
    if edit:
        assert d["changed"]["detected"] == (lang == "en")
    if arm == "plain":
        assert d["profile"]["clean"] > .01


@pytest.mark.parametrize("bad", [
    ["--s36", "ru", "fast", "1"],
    ["--s36", "en", "ar", "12"],
    ["--s36", "en", "ar", "1", "--seed", "0"],
    ["--s33", "ar", "0", "--plain"],
])
def test_s36_rejects_mismatched_metadata(bad):
    from research.word_tracks import profile_cli
    with pytest.raises(SystemExit):
        profile_cli.main(["input.json", *bad])
