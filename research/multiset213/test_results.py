"""Audit the published cells and reproduce counts without any source texts."""

from collections import Counter
import json
from pathlib import Path

import pytest

from .codec import PROFILES, S205
from .study import EVENTS, HISTORY, LENGTHS, SPLITS, summarize

RESULTS = Path(__file__).with_name("results")


def records(split):
    path = RESULTS / (split + ".jsonl")
    return list(map(json.loads, path.read_text().splitlines()))


@pytest.mark.parametrize("split", SPLITS)
def test_complete_trial_and_recalculated_summary(split):
    rows = records(split)
    assert len(rows) == 240
    assert {(r["index"], r["n"]) for r in rows} == {
        (i, n) for i in range(*SPLITS[split]) for n in LENGTHS
    }
    assert summarize(rows) == json.loads((RESULTS / (split + ".json")).read_text())
    for row in rows:
        assert set(row) == {"index", "n"} | {p.name for p in PROFILES}
        for p in PROFILES:
            cell = row[p.name]
            if cell["clean"] == "refused":
                assert not any(ev in cell for ev in EVENTS[1:])
                continue
            assert cell["width"] == p.width(cell["depth"])
            assert cell["edits"] > 0 and not cell["outside"]
            assert cell["clean"] == cell["mix"] == cell["group"] == "ok"
            if cell["depth"] == 2:
                assert all(cell[ev] == "ok" for ev in EVENTS)


def test_published_baseline_agrees_with_s211_article_by_article():
    archive = {
        (r["index"], r["n"]): r["trials"]["bag"]
        for r in map(json.loads, HISTORY.read_text().splitlines())
    }
    for record in records("s211"):
        ref = archive[record["index"], record["n"]]
        for field in EVENTS + ("edits", "cost", "width"):
            assert ref.get(field) == record[S205.name].get(field)


@pytest.mark.parametrize("split", SPLITS)
def test_message_independent_histograms(split):
    report = json.loads((RESULTS / (split + "-span.json")).read_text())
    rows = records(split)
    for n in LENGTHS:
        for p in PROFILES:
            group = [r[p.name] for r in rows if r["n"] == n]
            cell = report[str(n)][p.name]
            counts = Counter({int(k): v for k, v in cell["histogram"].items()})
            assert counts.total() == 80
            assert all(k == 0 or 0 < k <= 65536 and k.bit_count() == 1 for k in counts)
            assert counts[0] == cell["zero"]
            assert counts[65536] == cell["full"]
            assert cell["fraction"] == sum(k * v for k, v in counts.items()) / (80 * 65536)
            assert sum(v["blocked"] is True for v in group) <= counts[0]
            assert sum(v["rank"] == p.width(1) for v in group) <= counts[65536]


def test_markdown_matches_results():
    from .tables import render

    assert (RESULTS.parent / "TABLES.md").read_text() == render()


def test_dev_only_third():
    from .third_dev import summary

    rows = records("third-dev")
    assert summary(rows) == json.loads((RESULTS / "third-dev.json").read_text())
    for row in rows:
        cell = row["third"]
        if cell["clean"] == "ok":
            assert cell["depth"] == 3 and cell["ready"]
            for field in EVENTS + ("burst2", "split2", "merge2"):
                if field in cell:
                    assert cell[field] == "ok"


def test_full_message_diagnostic():
    from .exact import cases

    exact = json.loads((RESULTS / "exact.json").read_text())
    for old, row in zip(cases(RESULTS), exact, strict=True):
        assert old["index"] == row["index"]
        for name in ("S205", "P10"):
            size = row[name]["messages"]
            assert 0 <= size <= 65536
            assert not old[name]["blocked"] or size == 0
            assert not row[name]["reachable"] or size > 0
            assert (old[name]["clean"] == "ok") == row[name]["reachable"]


@pytest.mark.parametrize("split", SPLITS)
def test_extension_is_separate_and_reproducible(split):
    from .extension import EVENTS as T_EVENTS, preferred, summarize as rescore

    rows = records("third-" + split)
    stored = json.loads((RESULTS / "extension.json").read_text())[split]
    result = rescore(rows, SPLITS[split][0])
    assert result == stored
    lower, third, combined = (stored[key] for key in ("lower", "third", "combined"))
    assert lower["sent"] + third["sent"] - stored["both"] == combined["sent"]
    assert third["sent"] == combined["by_depth"]["3"]["n"]
    for row in rows:
        assert preferred(row) == max(
            (row["lower"], row["third"]), key=lambda item: item.get("depth", 0)
        )
        for field in ("lower", "third"):
            v = row[field]
            if v.get("ready"):
                assert all(v[ev] == "ok" for ev in T_EVENTS if ev in v)
            if field == "third" and v["clean"] == "ok":
                assert v["depth"] == 3 and v["ready"]
    if split == "dev":
        previous = json.loads((RESULTS / "third-dev.json").read_text())
        for name in ("lower", "third"):
            for field in ("cost", "edits", "outcomes", "ready"):
                assert stored[name][field] == previous[name][field]


def test_exact_all_messages_and_first_diagnostics_match():
    from .all_messages import summarize as all_summary

    report = json.loads((RESULTS / "all-messages.json").read_text())
    first = {r["index"]: r for r in json.loads((RESULTS / "exact.json").read_text())}
    seen = set()
    for split, (start, stop) in SPLITS.items():
        rows = report[split]["articles"]
        assert [r["index"] for r in rows] == list(range(start, stop))
        assert report[split]["summary"] == all_summary(rows)
        span = json.loads((RESULTS / (split + "-span.json")).read_text())["1000"]
        old = {r["index"]: r for r in records(split) if r["n"] == 1000}
        for name in ("S205", "P10"):
            s = report[split]["summary"][name]
            assert s["fraction"] <= span[name]["fraction"]
            assert s["full"] <= span[name]["full"]
            assert s["empty"] >= span[name]["zero"]
            for row in rows:
                i = row["index"]
                cell = row[name]
                ref = old[i][name]
                assert 0 <= cell["messages"] <= 65536
                assert not ref["blocked"] or cell["messages"] == 0
                assert ref["clean"] != "ok" or cell["reachable"]
                assert not ref["outside"] or not cell["reachable"]
                assert cell["missed"] == (ref["clean"] != "ok" and cell["reachable"])
                if i in first:
                    seen.add(i)
                    for key in ("messages", "reachable"):
                        assert first[i][name][key] == cell[key]
    assert seen == set(first)
