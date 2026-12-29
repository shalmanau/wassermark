"""One preassigned degradation at every index; no unrecorded fallback image."""
import hashlib
import json
from pathlib import Path
from collections import Counter

from research.paper10 import ordered

CASES = ("normal", "partial", "conflict", "negative")

BASE = Path(__file__).parents[1]/"research"/"paper10"


def test_identical_units_and_no_dropped_images():
    trial = json.loads((BASE/"degraded.json").read_bytes())
    original = json.loads((BASE/"order.json").read_bytes())
    want = {(i,c) for i in range(16) for c in CASES}
    assert trial["input"] == hashlib.sha256((BASE/"order.json").read_bytes()).hexdigest()
    assert trial["dpi"] == 90 and all(trial["models"] == x["models"] for x in original)
    assert len(trial["rows"]) == len(original) == len(want)
    for before, after in zip(original,trial["rows"],strict=True):
        index = (after["i"],after["case"])
        assert (before["i"],before["case"]) == index
        want.remove(index)
        assert [round(.6*d) for d in before["shape"]] == after["shape"]
        assert before["pixels"] != after["pixels"]
        assert ("ocr" in after) != ("skip" in after)
    assert not want


def test_paired_ledger_and_alternatives():
    clean = json.loads((BASE/"order_scores.json").read_bytes())
    changed = json.loads((BASE/"degraded_scores.json").read_bytes())
    original = {(r["i"],r["condition"][:-4]):r["order"]["status"] for r in clean["rows"]
                if r["condition"].endswith("_ocr")}
    assert len(original) == len(changed["rows"]) == 64
    for case in CASES:
        rows = [r for r in changed["rows"] if r["case"] == case]
        assert sorted(r["i"] for r in rows) == list(range(16))
        assert changed["paired"][case] == Counter(
            original[r["i"],case]+"_to_"+r["order"]["status"] for r in rows)
        for mode in ordered.MODES:
            assert changed["summary"][case][mode] == Counter(r[mode]["status"] for r in rows)
