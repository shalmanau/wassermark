"""Recompute the aggregate figures from the public, text-free tables."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from math import sqrt
from pathlib import Path

from .protocol import CHANNELS, LIMITS, WRITERS


def rate(records, reader):
    n = len(records)
    k = sum(r.get(reader) == "ok" for r in records)
    if not n:
        return dict(ok=k, n=n, wilson95=None)
    z = 1.959963984540054
    centre = (k + z*z/2)/(n+z*z)
    half = z*sqrt(k*(1-k/n) + z*z/4)/(n+z*z)
    return dict(ok=k, n=n, wilson95=[round(max(0, centre-half), 4), round(min(1, centre+half), 4)])


def table(rows, category, reader):
    return {k: rate([r for r in rows if r[category] == k], reader)
            for k in sorted({r[category] for r in rows})}


def paired(rows):
    by_id = {w: {int(r["index"]): r for r in rows if r["writer"] == w} for w in WRITERS}
    assert by_id["new"].keys() == by_id["old"].keys()
    pairs = [(r, by_id["old"][i]) for i, r in by_id["new"].items()]
    assert len(pairs)*2 == len(rows)
    outcomes = ("neither", "old_only", "new_only", "both")

    def counts(selected):
        out = dict.fromkeys(outcomes, 0)
        for a, b in selected:
            out[outcomes[2*(a.get("new") == "ok") + (b.get("old") == "ok")]] += 1
        return out

    ready = [(a,b) for a,b in pairs if a["clean"] == b["clean"] == "ok"]
    changed = [(a,b) for a,b in ready if a["change"] == b["change"] == "words"]
    matched = [(a,b) for a,b in changed if a["input_sha"] == b["input_sha"]]
    return dict(all=counts(pairs), ready=counts(ready), changed_words=counts(changed),
                same_input_changed_words=counts(matched))


def method(rows, sample, writer):
    rows = [r for r in rows if r["writer"] == writer]
    ready = [r for r in rows if r["clean"] == "ok"]
    literal = [r for r in ready if r["change"] != "copy"]
    lexical = [r for r in ready if r["change"] == "words"]
    reviewed = [r for r in sample if r["writer"] == writer]
    assert len({r["index"] for r in ready}) == len(ready)
    quality = dict(
        segments=len(reviewed), meaning=Counter(r["meaning"] for r in reviewed),
        issues=sum(int(r["language_issue"]) for r in reviewed),
    )
    if reviewed and reviewed[0]["scope"] == "local":
        keep = {r["index"] for r in reviewed if r["meaning"] == "ok"}
        quality["reading_on_preserved"] = rate([r for r in lexical if r["index"] in keep], writer)
    return dict(
        all=rate(rows, writer),
        ready=rate(ready, writer),
        changed_text=rate(literal, writer),
        changed_words=rate(lexical, writer),
        change=table(ready, "change", writer),
        groups=table(lexical, "groups", writer),
        mode=table(lexical, "mode", writer),
        readers={w: Counter(r[w] for r in ready) for w in WRITERS},
        readers_changed_words={w: Counter(r[w] for r in lexical) for w in WRITERS},
        corrected_exact=sum(int(r[writer + "_corrected"]) for r in lexical if r[writer] == "ok"),
        totals={k: sum(int(r[k]) for r in ready) for k in
                ("segments", "words", "surface", "before", "after", "edits", "numbers")},
        review=quality,
    )


def summarize(clean, trials, sample, scopes):
    report = {"clean": {}}
    for writer in WRITERS:
        selected = [r for r in clean if r["writer"] == writer]
        assert len(selected) == 80 and {int(r["index"]) for r in selected} == set(range(80))
        report["clean"][writer] = dict(
            results=Counter(r["clean"] for r in selected),
            readers={w: Counter(r[w] for r in selected if r["clean"] != "refused") for w in WRITERS},
        )
    for scope in scopes:
        for channel in CHANNELS:
            def subset(data):
                return [r for r in data if r["scope"] == scope and r["channel"] == channel]
            relevant = subset(trials)
            assert len(relevant) == 2*LIMITS[scope]
            assert {int(r["index"]) for r in relevant} == set(range(LIMITS[scope]))
            result = {w: method(relevant, subset(sample), w) for w in WRITERS}
            result["paired"] = paired(relevant)
            report[scope+"_"+channel] = result
    return report


def from_csv(folder):
    def records(name):
        with (folder/f"{name}.csv").open() as stream:
            return list(csv.DictReader(stream))
    data = summarize(records("clean"), records("trials"), records("sample"), LIMITS)
    if data != json.loads((folder/"summary.json").read_bytes()):
        raise ValueError("CSV and summary.json disagree")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, default=Path(__file__).parent, nargs="?")
    print(json.dumps(from_csv(p.parse_args().folder), indent=2))
