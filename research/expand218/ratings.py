"""Reconstruct the two blinded panels and aggregate edits by article."""

from pathlib import Path
import json
from random import Random
from collections import Counter
import argparse
from research.mixtures212.probe import article
from research.mixtures212.voices import entries
from .evaluate import truncate

HERE = Path(__file__).parent


def panel(source, review, key):
    rows = json.loads((HERE / "confirm.json").read_text())
    keys = []
    tasks = []
    for r in rows:
        if r["n"] != 1000:
            continue
        for m in ["base", "extra"]:
            for j in [3, 5, 6]:
                trial = r[m]["trials"][j]
                if not trial["present"]:
                    continue
                doc = article(source, r["index"])
                if m == "base":
                    doc = truncate(doc)
                cases = []
                for (vs, gap, last), k in zip(
                    entries(doc), trial["choices"], strict=True
                ):
                    if not k:
                        continue
                    a, b = vs[0]["text"], vs[k]["text"]
                    if (a, b) not in tasks:
                        tasks.append((a, b))
                    cases.append((a, b))
                keys.append((r["index"], m, j, cases))
    Random(221).shuffle(tasks)
    review.write_text(
        json.dumps(
            {f"{j + 100}": dict(before=a, after=b) for j, (a, b) in enumerate(tasks)},
            ensure_ascii=False,
            indent=2,
        )
    )
    key.write_text(
        json.dumps(
            [(i, m, j, [tasks.index(p) + 100 for p in cs]) for i, m, j, cs in keys]
        )
        + "\n"
    )


def report():
    keys = json.loads((HERE / "assignments.json").read_bytes())
    votes = [json.loads((HERE / f"judge{i}.json").read_bytes()) for i in [1, 2]]
    assert (
        list(sorted(votes[0]))
        == list(sorted(votes[1]))
        == list(map(str, range(100, 237)))
    )
    scores = {int(k): max(v[k][0] for v in votes) for k in votes[0]}
    print(
        "first, second, union",
        *[Counter(k[0] for k in v.values()) for v in votes],
        Counter(scores.values()),
    )
    print("agreement", sum(votes[0][k][0] == votes[1][k][0] for k in votes[0]))
    for m in ["base", "extra"]:
        for j in [3, 5, 6]:
            rows = [cs for _, method, idx, cs in keys if method == m and idx == j]
            print(
                m,
                j,
                len(rows),
                Counter(max(scores[k] for k in route) for route in rows),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panel", nargs=3, type=Path)
    args = p.parse_args()
    if args.panel:
        panel(*args.panel)
    else:
        report()
