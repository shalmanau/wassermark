"""Measure edited surface and overlap with earlier judgments, not new quality."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from research.meaning_fluency.measure import records
from research.meaning_native.panels import emit, lines

SECTIONS = (
    ("development", ("guard1810", "guard1811", "guard1812"), (0, 1, 2), None),
    ("record32", ("checkFinal",), (4,), ("holdoutSecond.jsonl", "roundTwo")),
    ("latin", ("lettersFinal",), (5,), ("lettersTest.jsonl", "roundThree")),
)


def collect(root, versions, grade):
    sent, used, serious, minor, unknown, edits, stress = [], 0, 0, 0, 0, [], 0
    seconds, all_ids = [], []
    for key in versions:
        for record in lines(root / key / "metrics.jsonl"):
            did = record["id"]
            all_ids.append(did)
            sample = record["trials"]["raw0"]
            seconds.append(sample["seconds"])
            if not sample["ok"]:
                continue
            assert sample["reading"]["retyped"]["exact"]
            sent.append(did)
            edits.append(sample["changes"])
            stress += sum(sample["reading"][f"word{i}"]["exact"] for i in range(3))
            if grade:
                diff = json.loads((root / key / (did + ".raw0.diff")).read_bytes())
                for e in diff:
                    used += 1
                    state = grade.get((did, e["start"], e["end"], e["text"]))
                    serious += state == 2
                    minor += state == 1
                    unknown += state is None
    return dict(
        n=len(all_ids), sent=len(sent), edits=sum(edits), median=median(edits),
        stress=stress, stress_n=len(sent) * 3, stress_rate=stress / (len(sent) * 3),
        known_severe=serious, known_minor=minor, unrated=unknown, checked=used,
        write_only_ms=median(seconds) * 1000, succeeded=sent, ids=all_ids,
    )


def compare(root, output):
    summary = {}
    for key, base, indices, review in SECTIONS:
        grade = {}
        if review:
            for i, _, bank, labels in records(root / base[0], root / review[0], root / review[1]):
                for e, value in zip(bank, labels, strict=True):
                    grade[i, e.start, e.end, e.text] = value
        trials = {}
        for case in ("prior", "A", "B"):
            paths = base if case == "prior" else [f"prec{case}{i}" for i in indices]
            trials[case] = stats = collect(root, paths, grade)
            assert stats["ids"] == trials["prior"]["ids"]
            print(key, case, *(stats[v] for v in (
                "sent", "edits", "stress", "stress_n", "known_severe", "known_minor", "unrated"
            )))
        summary[key] = trials
    emit(output, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    compare(**vars(p.parse_args()))
