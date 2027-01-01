"""Audit the current selector and read back every printed result."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

from wassermark.meaning_channel import profile, receive_fixed, recover, V0
from wassermark.meaning_reviewcost import ReviewCost, surcharge
from wassermark.meaning_select import _CELLS, _HALF, _edges, _split, select
from wassermark.meaning_text import _pieces, apply

from .bounds import HERE, LAYOUTS, MODES, OLD, cases, documents, measure

OPEN = {"limited", "reader", "projection"}


def failure(choices, width, row):
    """Classify *negative* select results by the current _solve branch."""
    if not row["allowed"]:
        return "outside"
    edges = _edges(choices, width)
    n = len(edges)
    rank = row["rank"]
    if n == rank:
        return "unique"
    if n * (1 << rank) <= _CELLS:
        return "dynamic"
    if n * (1 << (n - rank)) <= 2_000_000:
        return "coset"
    if _split(edges)[0] <= _HALF:
        return "join"
    return "limited"


def weighted(style, trial):
    return [
        replace(c, cost=round(c.cost + style.local(e) + surcharge(e.kind), 4))
        for c, e in zip(trial.choices, trial.variants, strict=True)
    ]


def validate(text, trial, message, take):
    marked = apply(text, [trial.variants[i] for i in take])
    projection = profile(trial.mode, _pieces(marked)).value() % (1 << trial.width)
    if projection != trial.goal:
        return "projection"
    if trial.layout == "tag":
        read = recover(marked, checks=V0)
        ok = (
            getattr(read, "message", None) == message
            and read.method == trial.mode
            and not read.corrected
        )
    else:
        ok = receive_fixed(marked, 32, trial.mode) == int(message, 16)
    return "ok" if ok else "reader"


def deliver(text, style, trial, message, row):
    choices = weighted(style, trial)
    take = select(choices, trial.target, trial.width)
    if take is None:
        return dict(result=failure(choices, trial.width, row))
    assert row["allowed"]
    status = validate(text, trial, message, take)
    return dict(result=status, edits=len(take))


def aggregate(data):
    summary = {}
    for layout in LAYOUTS:
        for mode in MODES:
            cells = [doc[layout][mode] for doc in data.values()]
            row = dict(Counter(c["result"] for c in cells))
            passed = [c["edits"] for c in cells if c["result"] == "ok"]
            row["edits"] = median(passed) if passed else None
            summary[layout + "-" + mode] = row
        union = Counter()
        for d in data.values():
            status = {d[layout][m]["result"] for m in MODES}
            if "ok" in status:
                union["ok"] += 1
            elif status & OPEN:
                union["unresolved"] += 1
            else:
                union["impossible"] += 1
        summary[layout + "-any"] = dict(union)
    return summary


def run(base):
    bounds = json.loads((HERE / "bounds.json").read_text())["documents"]
    data = {k: {} for k in OLD}
    for corpus, did, text, message, bank in documents(base):
        doc = {k: {} for k in LAYOUTS}
        style = ReviewCost(text)
        for p, case in cases(text, message, bank):
            row = bounds[corpus][did][case.layout][case.mode]
            assert measure(p, case) == row
            doc[case.layout][case.mode] = deliver(text, style, case, message, row)
        data[corpus][did] = doc
        if len(data[corpus]) % 10 == 0:
            print(corpus, len(data[corpus]))
    summary = {k: aggregate(v) for k, v in data.items()}
    for k, tables in summary.items():
        for label, stats in tables.items():
            print(k, label, stats)
    out = dict(summary=summary, documents=data)
    (HERE / "delivery.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)
