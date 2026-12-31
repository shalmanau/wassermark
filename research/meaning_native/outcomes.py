"""Reduce S169 technical logs and blinded votes with document-level denominators."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import comb, sqrt
from pathlib import Path
from statistics import median

from .panels import emit, lines


def fraction(k, n):
    if not n:
        return {"k": k, "n": n}
    z = 1.959963985
    p = k / n
    scale = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / scale
    h = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / scale
    return dict(k=k, n=n, rate=p, wilson95=[max(0.0, mid - h), min(1.0, mid + h)])


def compare(a, b):
    """Two-sided exact McNemar conditional on the number of discordant pairs."""
    assert set(a) == set(b)
    better = sum(bool(a[k]) and not b[k] for k in a)
    worse = sum(bool(b[k]) and not a[k] for k in a)
    n = better + worse
    p = 2 * sum(comb(n, k) for k in range(min(better, worse) + 1)) / (2**n)
    return dict(local_only=better, comparison_only=worse, p=min(1.0, p))


def summary(rows, reference):
    n = len(rows)
    assert n == len(reference) and n == len({row["id"] for row in rows})
    assert {row["id"] for row in rows} == {row["id"] for row in reference}
    out = dict(n=n, words=[min(r["words"] for r in rows), max(r["words"] for r in rows)])
    out["trials"] = {}
    for trial in rows[0]["trials"]:
        items = [r["trials"][trial] for r in rows]
        ok = [r for r in items if r["ok"]]
        good = len(ok)
        reads = [r["reading"] for r in ok]
        attacks = [t[k] for t in reads for k in ("word0", "word1", "word2") if k in t]
        record = dict(
            delivery=fraction(good, n),
            refused=sum("reading" not in r for r in items),
            wrong=sum(r.get("reading", {}).get("copy", {}).get("wrong", False) for r in items),
            retyped=sum(t["retyped"]["exact"] for t in reads),
            retyped_wrong=sum(t["retyped"]["wrong"] for t in reads),
            stress_exact=sum(x["exact"] for x in attacks),
            stress_wrong=sum(x["wrong"] for x in attacks),
            stress_n=len(attacks),
            modes=dict(Counter(t["copy"]["method"] for t in reads)),
        )
        if good:
            record["median_edits"] = median(r["changes"] for r in ok)
            record["median_read_ms"] = 1000 * median(t["copy"]["seconds"] for t in reads)
        out["trials"][trial] = record
    out["seeds_per_document"] = dict(
        sorted(
            Counter(
                sum(r["trials"][k]["ok"] for k in ("raw0", "raw1", "raw2")) for r in rows
            ).items()
        )
    )
    out["all_three_messages"] = fraction(
        sum(all(r["trials"][k]["ok"] for k in ("raw0", "raw1", "raw2")) for r in rows), n
    )
    if all(r.get("proposals") is not None for r in rows):
        times = [r["proposals"] + r["prepare"] + r["trials"]["raw0"]["seconds"] for r in rows]
        out["writer_sec"] = dict(
            first=times[0], median_later=median(times[1:]), max_later=max(times[1:])
        )
    out["capacity_median"] = median(r["capacity"] for r in rows)
    out["reference"] = dict(
        delivery=fraction(sum(r["clean"] for r in reference), n),
        unformatted=sum(r["unformatted"] for r in reference),
        number_sequences_changed=sum(not r["numbers_same"] for r in reference),
        writer_s=median(r["writing"] for r in reference[1:]),
        reader_s=median(r["reading"] for r in reference[1:]),
    )
    out["paired"] = compare(
        {r["id"]: r["trials"]["raw0"]["ok"] for r in rows},
        {r["id"]: r["clean"] for r in reference},
    )
    return out


def assess(vote, output, groups):
    assert vote["reviewed"] is True and output in ("A", "B")
    for kind in ("meaning", "a_major", "a_minor", "b_major", "b_minor"):
        indices = vote[kind]
        assert isinstance(indices, list)
        assert all(type(index) is int and 1 <= index <= groups for index in indices)
    severe = bool(vote[output.lower() + "_major"])
    minor = bool(vote[output.lower() + "_minor"])
    meaning = bool(vote["meaning"])
    return dict(
        meaning=meaning,
        major=severe,
        minor=minor,
        passable=not (severe or meaning),
        clean=not (severe or minor or meaning),
    )


def reviewed(rows, reference, panels, report):
    key = json.loads((panels / "assignment.json").read_text())["key"]
    ids = {r["id"] for r in rows}
    local = {r["id"] for r in rows if r["trials"]["raw0"]["ok"]}
    other = {r["id"] for r in reference if r["clean"]}
    assert ids == {r["id"] for r in reference}
    all_votes = {}
    for reviewer in ("one", "two"):
        for vote in json.loads((panels / reviewer / "review.json").read_text()):
            case = vote["case"]
            assert case not in all_votes and key[case]["reviewer"] == reviewer
            all_votes[case] = vote
    assert set(key) == set(all_votes)
    grouped = defaultdict(list)
    for case, v in all_votes.items():
        row = key[case]
        grouped[(row["arm"], row["id"])].append(assess(v, row["output"], row["groups"]))
    comparison = {}
    out = {}
    for arm, expected in (("local", local), ("comparison", other)):
        assert expected == {i for a, i in grouped if a == arm}
        sub = {i: grouped[arm, i] for i in sorted(expected)}
        votes = {}
        for i, records in sub.items():
            assert 1 <= len(records) <= 2
            votes[i] = {
                k: (all if k in ("passable", "clean") else any)(r[k] for r in records)
                for k in ("passable", "clean", "major", "minor", "meaning")
            }
        comparison[arm] = {i: votes.get(i, {}).get("passable", False) for i in sorted(ids)}
        common = [v for v in sub.values() if len(v) == 2]
        out[arm] = dict(
            passed=fraction(sum(v["passable"] for v in votes.values()), len(ids)),
            spotless=fraction(sum(v["clean"] for v in votes.values()), len(ids)),
            defects={k: sum(v[k] for v in votes.values()) for k in ("major", "meaning", "minor")},
            shared=len(common),
            agree=sum(v[0]["passable"] == v[1]["passable"] for v in common),
            decisions=votes,
        )
    out["paired"] = compare(comparison["local"], comparison["comparison"])
    report["review"] = out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("local", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--panels", type=Path)
    p.add_argument("--peer", type=Path)
    args = p.parse_args()
    rows = lines(args.local / "metrics.jsonl")
    other = json.loads((args.reference / "summary.json").read_text())
    report = summary(rows, other)
    if args.peer:
        previous = lines(args.peer / "metrics.jsonl")
        assert len(previous) == len(rows)
        other = [{"id": r["id"], "clean": r["trials"]["raw0"]["ok"]} for r in previous]
        a = {r["id"]: r["trials"]["raw0"]["ok"] for r in rows}
        b = {r["id"]: r["clean"] for r in other}
        report["previous"] = dict(
            delivery=fraction(sum(b.values()), len(a)),
            paired=compare(a, b),
        )
        report["review_arms"] = {"local": "current", "comparison": "f2081bb"}
    if args.panels:
        reviewed(rows, other, args.panels, report)
    emit(args.output, report)
