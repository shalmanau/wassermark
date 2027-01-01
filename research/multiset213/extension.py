"""Exploratory second split for T. No changes to the first trial's functions."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path

from research.holdout198.cache import documents, fetch
from research.holdout198.study import messages, EVAL_HASH
from wassermark.meaning_native import prepare, safe_bank

from .study import middle
from .third_dev import EVENTS, T, evaluate, read16, strong


def preferred(row):
    # A branch whose writer refused is represented by {"clean": "refused"}.
    return row["third"] if "depth" in row["third"] else row["lower"]


def measure(cells):
    sent = [v for v in cells if "depth" in v]
    return dict(
        n=len(cells),
        sent=len(sent),
        ready=sum(v["ready"] for v in sent),
        cost=middle(v["cost"] for v in sent),
        edits=middle(v["edits"] for v in sent),
        outcomes={
            ev: dict(Counter(v.get(ev, "skipped") for v in (cells if ev == "clean" else sent)))
            for ev in EVENTS
        },
    )


def summarize(rows, start):
    assert [r["index"] for r in rows] == list(range(start, start + 80))
    both = [r for r in rows if "depth" in r["lower"] and "depth" in r["third"]]
    report = dict(
        n=len(rows),
        both=len(both),
        paired_cost=middle(r["third"]["cost"] - r["lower"]["cost"] for r in both),
        raw_accept=sum(r["raw_accept"] for r in rows),
    )
    for name in ("lower", "third", "combined"):
        cells = [preferred(r) if name == "combined" else r[name] for r in rows]
        result = report[name] = measure(cells)
        result["by_depth"] = {
            str(d): measure([v for v in cells if v.get("depth") == d])
            for d in (1, 2, 3) if any(v.get("depth") == d for v in cells)
        }
    return report


def run(root, output):
    source = root / "test.jsonl"
    assert sha256(source.read_bytes()).hexdigest() == EVAL_HASH
    dev = list(map(json.loads, (output / "third-dev.jsonl").read_text().splitlines()))
    report = {"dev": summarize(dev, 0)}
    rows = []
    with (output / "third-s211.jsonl").open("w") as log:
        for i, did, _, text in documents(source, 80, 160, [1000]):
            raw, _ = fetch(root / "cache" / "1000" / (did + ".json"), text)
            bank = safe_bank(text, prepare(text, raw))
            msg = messages(i, did, [None] * 160)["raw0"][-4:]
            geometry = T.geometry(text, bank)
            lower = T.send16(text, msg, bank, geometry=geometry)
            third = strong(text, msg, geometry)
            row = dict(
                index=i, raw_accept=read16(text) is not None,
                lower=evaluate(lower, text, msg, did),
                third=evaluate(third, text, msg, did),
            )
            assert preferred(row) is row["third" if third else "lower"]
            rows.append(row)
            print(json.dumps(row, separators=(",", ":")), file=log, flush=True)
            print(i, flush=True)
    report["s211"] = summarize(rows, 80)
    (output / "extension.json").write_text(json.dumps(report, indent=2) + "\n")
    for split, result in report.items():
        for name in ("lower", "third", "combined"):
            cell = result[name]
            print(split, name, cell["sent"], cell["cost"], cell["outcomes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
