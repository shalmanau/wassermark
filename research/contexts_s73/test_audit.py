from collections import Counter
import json
import os
from pathlib import Path

import pytest

from research.contexts_s73 import audit
from research.contexts_s73.items import HERE, ARMS, jobs
from research.trace_s49.audit import BASE, digest
from research.word_pivots.controls import calibrated, HALF
from research.live_trial_s55.workload import KEYS


@pytest.mark.parametrize("profile", ["ar4", "paired"])
def test_verify_every_source(tmp_path, profile):
    spec = audit.read(HERE / (profile + ".json"))
    manifest = {s: digest((BASE / s).read_bytes()) for s in [spec["entry"], *spec["files"]]}
    manifest["questions.jsonl"] = digest((HERE / "questions.jsonl").read_bytes())
    path = tmp_path / "source_manifest.json"
    path.write_text(json.dumps(manifest))
    assert audit.source(tmp_path, profile) == (manifest["questions.jsonl"], list(jobs()))
    manifest["unexpected"] = "0"*64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        audit.source(tmp_path, profile)


@pytest.mark.parametrize("profile", ["ar4", "paired"])
def test_blinded_keys(tmp_path, profile, monkeypatch):
    rows = [(family + j["source"] + j["arm"], j, dict(text="OK"))
            for family in audit.GROUPS[profile] for j in jobs()
            if profile == "ar4" or j["lang"] == "en"]
    assert len(rows) == 108
    audit.panels(rows, profile, tmp_path, False)
    for k in range(3):
        data = list(audit.masked(rows, k))
        assert len(data) == 36
        assert all(list(item) == ["prompt"] for _, item, _ in data)
        for i in [1, 2]:
            folder = tmp_path / audit.packet_key(profile, k) / str(i)
            assert "S73" in (folder / "RULES.md").read_text()
            assert len(list(folder.glob("q*.md"))) == 6
            (folder / "ratings.txt").write_text("".join(
                f"{j} 11111\n" if i == 1 else f"{j} 01111 test\n" for j in range(1, 37)))
    monkeypatch.setattr(audit, "HERE", tmp_path)
    audit.panels(rows, profile, tmp_path, True)
    qualities = audit.read(tmp_path / ("quality_" + profile + ".json"))
    for i, marks in [("1", "11111"), ("2", "01111")]:
        result = qualities[i]["rows"]
        assert set(result) == {tag for tag, _, _ in rows}
        assert Counter(s["marks"] for s in result.values()) == {marks: 108}


def test_pivot_cuts_are_precise():
    import numpy as np
    for lang in ("ru", "en"):
        with np.load(HERE.parent / "word_pivots" / (lang + "_controls.npz")) as data:
            for i, key in enumerate(KEYS[lang]):
                refs = [arr[HALF[lang]//2:HALF[lang], 1, i] for arr in data.values()]
                assert all(np.array_equal(a,b) for a,b in zip(refs,audit.calibration(lang)[key],strict=True))
                for alpha, cut in audit.thresholds(lang, {"key": key}, "pivot").items():
                    assert calibrated(cut, refs) <= float(alpha)
                    assert calibrated(np.nextafter(cut, 1.), refs) > float(alpha)


def test_two_language_scoring_on_prior_controls():
    tok_path = os.environ.get("WM_QWEN_TOKENIZER")
    if not tok_path:
        pytest.skip("Optional pinned Qwen tokenizers")
    tok_path = Path(tok_path)
    models = tok_path.parents[1]
    pool = HERE.parent / "grounded_s60" / "evidence" / "ar4" / "profile" / "ar4.jsonl"
    archive = list(map(json.loads, pool.read_bytes().splitlines()))
    archived = [next(r for r in archive if r["lang"] == lang and r["arm"] == "plain")
                for lang in ("ru", "en")]
    rows = []
    for r in archived:
        for j in jobs():
            if j["lang"] == r["lang"] and j["id"] == 1 and j["arm"] in ("split", "plain"):
                from wassermark.qwen25 import chat_text
                tokenizer = audit.tokenizer(models, "ar4")
                n = len(tokenizer.encode(chat_text(j["prompt"],j["system"]), add_special_tokens=False).ids)
                rows.append((j["lang"] + "-" + j["arm"], j, dict(r, arm=j["arm"], prompt_tokens=n)))
    out = audit.scoring(rows, models, tok_path)
    for lang in ("ru", "en"):
        plain = out[lang+"-plain"]["measures"]
        split = out[lang+"-split"]["measures"]
        assert set(plain) == set(ARMS[1:]) | {"first"}
        assert set(split) == {"first", "split"}
        for k in split:
            assert split[k]["values"] == plain[k]["values"]
            assert split[k]["thresholds"] == plain[k]["thresholds"]
