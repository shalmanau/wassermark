"""Balanced writer comparisons and reconstruction of anonymized reviews."""

import random

from research.meaning_native.panels import split_peers, render
from research.meaning_native.outcomes import assess, compare


def test_paired_coverage_is_symmetric_and_decisions_are_directional():
    versions = {"local": set(range(31)), "comparison": set(range(6, 40))}
    left, right = split_peers(versions, random.Random(12))
    double = set(left) & set(right)
    assert len({did for _, did in double}) == 10
    for arm, ids in versions.items():
        assert {k for a, k in left + right if a == arm} == ids
    for i in versions["local"] & versions["comparison"]:
        for reviewer in [left, right]:
            assert (("local", i) in reviewer) or (("comparison", i) in reviewer)
            if ("local", i) not in double:
                assert (("local", i) in reviewer) != (("comparison", i) in reviewer)
            else:
                assert ("comparison", i) in double
    _, _, groups = render("Окно выходит в сад.", "В сад выходит окно.")
    vote = dict(reviewed=True, meaning=[], a_major=[], a_minor=[1], b_major=[1], b_minor=[])
    assert assess(vote, "A", groups)["passable"] and not assess(vote, "A", groups)["clean"]
    assert not assess(vote, "B", groups)["passable"]
    vote["meaning"] = [1]
    assert not assess(vote, "A", groups)["passable"]
    assert compare({0: True, 1: True}, {0: False, 1: True})["local_only"] == 1


def test_pair_generator_emits_a_complete_key(tmp_path):
    import json
    from research.meaning_native.panels import generate

    src = tmp_path / "source.jsonl"
    src.write_text(json.dumps(dict(id="1", text="Шёл дождь.")) + "\n")
    for d in ("first", "second"):
        path = tmp_path / d
        path.mkdir()
        (path / "1.raw0.txt").write_text("Дождь шёл.")
        (path / "metrics.jsonl").write_text(
            json.dumps(dict(id="1", trials=dict(raw0=dict(ok=True)))) + "\n"
        )
    out = tmp_path / "out"
    generate(src, tmp_path / "first", tmp_path / "second", out, 1, peer=True)
    data = json.loads((out / "assignment.json").read_text())
    assert len(data["key"]) == 4 and len(data["edits"]) == 1
    assert {v["arm"] for v in data["key"].values()} == {"local", "comparison"}
