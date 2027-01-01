"""Aggregate the frozen replication and exploratory capacity strata."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from .summary import banks, evaluate, lengths, paired
from .audit import review, aggregate


def strata(metrics, rows):
    """Report unadjusted outcomes by the initial combinatorial upper bound."""
    start = {r["id"]: r["before"] for r in metrics}
    assert len(start) == len(metrics) == 60
    assert {r["id"] for r in rows} == set(start)
    out = {}
    for lo, hi in ((0, 35), (35, 45), (45, 55), (55, float("inf"))):
        selected = [
            (r["id"], r["old"]["clean"] == "ok", r["new"]["clean"] == "ok")
            for r in rows
            if lo <= start[r["id"]] < hi
        ]
        out[f"[{lo},{hi})"] = paired(selected)
    return out


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def run(root, output):
    data = root / "reserve"
    sample = root / "holdout.jsonl"
    digest = sha256(sample.read_bytes()).hexdigest()
    assert digest == "b4311ae6d33464016a89585be9e37e0054296f81edace8e9711bfa9f53e01efb"
    rows = read(data / "holdout.jsonl")
    metrics = json.loads((data / "holdout" / "metrics.json").read_text())
    ids = {r["id"] for r in metrics}
    assert len(ids) == len(metrics) == 60
    assert len(rows) == 180 and {(r["id"], r["trial"]) for r in rows} == {
        (doc, i) for doc in ids for i in range(3)
    }
    assert all(r["words"] == 1000 for r in metrics)
    extra = read(data / "lengths.jsonl")
    assert len(extra) == 120 and {(r["id"], r["setting"]) for r in extra} == {
        (doc, k) for doc in ids for k in ("short", "long")
    }
    judged = review(root / "review2", Path(__file__).with_name("labels2.json"))
    assert set(r["doc"] for r in judged) <= ids
    baseline = [
        json.loads((root / "holdout-base" / (r["id"] + ".json")).read_text())["seconds"] for r in metrics
    ]
    report = dict(
        data_sha256=digest,
        development={g: banks(root / "v8eval" / g) for g in ("dev", "wiki-extra", "gazeta")},
        holdout=banks(data / "holdout"),
        grading=aggregate(judged),
        trials=evaluate(rows),
        lengths=lengths(extra),
        pre_capacity=strata(metrics, rows),
        warm_baseline_median_s=median(baseline[1:]),
        paired_write_median_s=median(r["solve_s"] for r in rows),
    )
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
