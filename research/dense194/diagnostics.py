"""Aggregate exploratory screening on the 18 development articles."""

from __future__ import annotations

import json
from pathlib import Path
import re
from statistics import median, mean
import sys

from wassermark.meaning_boundary import bound
from wassermark.meaning_editor import local_edit
from wassermark.meaning_text import Edit
from .baselines import dataset

SCOPE = re.compile(
    r"(?i)\b(?:также|лишь|только|еще|ещё|тоже|ни|не|уже|ведь|кроме|же|даже|так|всё|ли|бы|именно|первый)\b"
)


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def order(root, dev):
    trials = read(root / "swaps2")
    t5 = {i: min(xy - xx, yx - yy) for i, xx, xy, yx, yy in read(root / "ranks")}
    rank = {i: y - x for i, x, y in read(root / "orderrank")}
    causal = {i: r - l for i, l, r in read(root / "qwen")}
    assert set(t5) == set(rank) == set(causal) == set(range(len(trials)))
    documents = dict(dataset(dev))
    baseline = {
        doc: [Edit(**x) for x in json.loads((root / "base" / (doc + ".json")).read_text())["bank"]]
        for doc in documents
    }
    candidates = {k: {d: [] for d in documents} for k in ("broad", "scope", "moderate", "strict")}
    for i, (doc, off, a, b, k, s, t, h) in enumerate(trials):
        original = s[a - off : b - off]
        assert documents[doc][a:b] == original
        edit = local_edit(s, t, off, "expand-" + k, 1.5)
        assert edit and (edit.start, edit.end) == (a, b)
        candidates["broad"][doc].append(edit)
        if SCOPE.search(original):
            continue
        candidates["scope"][doc].append(edit)
        if causal[i] >= -1.6 and rank[i] >= -0.8 and t5[i] >= -6:
            candidates["moderate"][doc].append(edit)
        if causal[i] >= 0.5 and rank[i] >= -0.25 and t5[i] >= -5:
            candidates["strict"][doc].append(edit)
    report = {}
    for name, variants in candidates.items():
        changes = [
            bound(t, baseline[d] + variants[d]) - bound(t, baseline[d]) for d, t in documents.items()
        ]
        report[name] = dict(
            candidates=sum(map(len, variants.values())),
            median_gain=median(changes),
            mean_gain=mean(changes),
        )
    return report


def run(root, dev, out):
    graph = read(root / "lexall")
    both = [r for r in graph if r["both"]]
    mono = [r for r in both if r["mono"]]
    space = json.loads((root / "spacing.json").read_text())
    report = dict(
        order=order(root, dev),
        reversible_07=sum(min(r["f"], r["b"]) >= 0.7 for r in read(root / "lex")),
        joint_dictionaries=dict(
            all=len(both), mono=len(mono), positions=len({(r["doc"], r["start"]) for r in mono})
        ),
        triangle_score_03=sum(r[2] >= 0.3 for r in read(root / "triangles")),
        candidates={
            name: len(read(root / name))
            for name in (
                "walk",
                "back",
                "parallel",
                "style",
                "triangles",
                *(f"{n}-{g}" for g in ("dev", "wiki-extra", "gazeta") for n in ("actors", "calendar")),
            )
        },
        spacing=dict(
            extra=sum(r["extra"] for r in space),
            median_gain=median(r["delta"] for r in space),
            mean_gain=mean(r["delta"] for r in space),
        ),
    )
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
