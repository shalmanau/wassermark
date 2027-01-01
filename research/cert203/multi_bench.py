"""Measure multi-edit bounds on the same covers as the one-edit protocol."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from random import Random
from time import process_time_ns

from research.rank201.observe import Project
from wassermark.meaning_text import _pieces

from .bench import documents, times
from .multiple import bound, rows

ORDERS = (1, 2, 3, 5, 10)
MODES = {"all": (1, 1, 1), "delete": (1, 0, 0), "replace": (0, 1, 0), "insert": (0, 0, 1)}
PRECISION = 100_000_000


def floor(q):
    return q.numerator * PRECISION // q.denominator


def stress(text, did, active, targets, trials):
    p = _pieces(text)
    pool = [t for t in p.tokens if t.isalpha()]
    ref = Project(p, active).value()
    empirical = []
    for k in ORDERS:
        hits = 0
        for trial in range(trials):
            rng = Random(f"cert203-{did}-{k}-{trial}")
            chosen = sorted(rng.sample(targets, k), reverse=True)
            out = text
            for j in chosen:
                a, b = p.starts[j], p.ends[j]
                kind = rng.randrange(3)
                change = ""
                if kind:
                    other = rng.choice(pool)
                    while other == p.tokens[j]:
                        other = rng.choice(pool)
                    change = other if kind == 1 else other + " " + text[a:b]
                out = out[:a] + change + out[b:]
            hits += int(Project(_pieces(out), active).value() == ref)
        empirical.append(hits)
    return empirical


def run(root, active, trials):
    results = []
    totals = {key: [Fraction(0)] * len(ORDERS) for key in MODES}
    records = []
    for series, did, text in documents(root):
        start = process_time_ns()
        counts = rows(text, active, include_singletons=False)
        scores = {}
        for name, weights in MODES.items():
            b = bound(counts, max(ORDERS), weights)
            values = [b.exact(k) for k in ORDERS]
            if name == "all":
                ms = (process_time_ns() - start) / 1e6
            totals[name] = [a + q for a, q in zip(totals[name], values)]
            scores[name] = [floor(q) for q in values]
        results.append(dict(series=series, id=did, lower=scores, cpu_ms=round(ms, 4)))
        records.append([r[0] for r in counts])
    assert len(results) == 80
    summary = {name: [floor(q / len(results)) for q in values] for name, values in totals.items()}
    performance = times(r["cpu_ms"] for r in results)
    print(summary, performance, flush=True)
    for (_, did, text), record, targets in zip(documents(root), results, records, strict=True):
        assert record["id"] == did
        record["sample"] = stress(text, did, active, targets, trials)
    sampled = [sum(col) for col in zip(*(q["sample"] for q in results))]
    print("sampled", sampled, "out of", trials * len(results), flush=True)
    return dict(
        orders=ORDERS,
        lower_denominator=PRECISION,
        lower=summary,
        single_mode_cpu_ms=performance,
        trials_per_document=trials,
        sampled=sampled,
        records=results,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("presets", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("--key", default="0-3-2-12")
    a.add_argument("--trials", type=int, default=4)
    args = a.parse_args()
    model = json.loads(args.presets.read_bytes())
    gates = frozenset(model if isinstance(model, list) else model[args.key])
    stamp = sha256(json.dumps(sorted(gates), ensure_ascii=False).encode()).hexdigest()
    result = run(args.root, gates, args.trials)
    args.dest.write_text(
        json.dumps(dict(profile=args.key, sorted_rules_sha256=stamp, **result)) + "\n"
    )
