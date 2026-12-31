"""Measure coverage and remaining known problems without treating new edits as rated."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from research.meaning_fluency.measure import records
from research.meaning_native.panels import emit, lines


def keyed(edit):
    return edit.start, edit.end, edit.text


def raw(edit):
    return edit["start"], edit["end"], edit["text"]


def summary(root, banks, source, panels, diagnostics):
    grades = {}
    for did, _, bank, issue in records(root / "auditFinal", source, panels):
        grades[did] = {keyed(e): label for e, label in zip(bank, issue, strict=True)}

    def one(name):
        metrics = []
        prior = Counter()
        relocated = Counter()
        by = {}
        for i in range(4):
            path = root / f"{name}{i}"
            for r in lines(path / "metrics.jsonl"):
                v = r["trials"]["raw0"]
                if not v["ok"]:
                    continue
                metrics.append(v)
                did = r["id"]
                edits = json.loads((path / (did + ".raw0.diff")).read_text())
                relocated["opening"] += sum(
                    e["kind"].startswith(("flex-time", "flex-frame", "flex-calendar"))
                    for e in edits
                )
                if i != 3:
                    continue
                g = grades.get(did, {})
                incoming = [g.get(raw(e), -1) for e in edits]
                prior.update(incoming)
                by[did] = incoming
        return dict(
            n=len(metrics),
            changes=sum(x["changes"] for x in metrics),
            openings=relocated["opening"],
            old_rating=dict(sorted(prior.items())),
            known_issues=prior[1] + prior[2],
            median_seconds=median(r["seconds"] for r in metrics),
            stress=sum(x["reading"]["word" + str(i)]["exact"] for x in metrics for i in range(3)),
            ids=by,
        )

    results = {name: one(name) for name in banks}
    emit(diagnostics, results)
    for k, row in results.items():
        print(k, {a: b for a, b in row.items() if a != "ids"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "source", "panels", "diagnostics"):
        p.add_argument(arg, type=Path)
    p.add_argument("banks", nargs="+")
    summary(**vars(p.parse_args()))
