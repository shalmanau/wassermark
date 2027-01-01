"""Check I195 on the two document cohorts reserved for a second profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bench import benchmark
from .pilot import SETS, data

CASES = {"coverage": [("coverage", "coverFinal")], "holdout": [("holdout", "auditFinal")]}
NAMES = ("C", "I", "J", "raw")
SCENARIOS = [(32, 1000, s, 8) for s in range(3)] + [(8, 500, 0, 3), (16, 500, 0, 3)]


def run(root, base):
    base.mkdir(exist_ok=True, parents=True)
    save = base / "covers"
    save.mkdir(exist_ok=True)
    SETS.update(CASES)
    rows = {cohort: list(data(root, cohort, base)) for cohort in CASES}
    given = {k for cohort in SETS if cohort not in CASES for k, *_ in data(root, cohort, base)}
    frozen = [k for docs in rows.values() for k, *_ in docs]
    assert len(given) == 278 and len(frozen) == len(set(frozen)) == 80 and given.isdisjoint(frozen)
    for bits, limit, seed, n in SCENARIOS:
        for cohort, docs in rows.items():
            dest = {
                name: base / f"{cohort}-{name}-{bits}-{limit}-{seed}-{n}-0.json" for name in NAMES
            }
            todo = [name for name in NAMES if not dest[name].exists()]
            if todo:
                print(cohort, flush=True)
                for name, result in benchmark(docs, todo, base, bits, limit, n, seed, save):
                    dest[name].write_text(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("root", type=Path)
    args.add_argument("base", type=Path)
    a = args.parse_args()
    run(a.root, a.base)
