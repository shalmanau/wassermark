"""Measure both-observer guarantees and the all-groups-safe hypothetical case."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import process_time_ns

from wassermark.meaning_text import _pieces

from .bench import documents, times
from .joint import joint
from .multi_bench import ORDERS, PRECISION, floor


def run(root, active):
    data = []
    totals = {k: [0] * len(ORDERS) for k in ("both", "one", "ranked")}
    for label, did, text in documents(root):
        groups = range(_pieces(text).n)
        start = process_time_ns()
        scores = joint(
            text, active, limit=max(ORDERS), safe_groups=groups, include_singletons=False
        )
        elapsed = (process_time_ns() - start) / 1e6
        record = dict(id=did, series=label, cpu_ms=round(elapsed, 4))
        for mode, old in totals.items():
            terms = [getattr(scores, mode).exact(k) for k in ORDERS]
            record[mode] = [floor(q) for q in terms]
            totals[mode] = [a + b for a, b in zip(old, terms)]
        assert all(
            a <= b <= c for a, b, c in zip(scores.both.mass, scores.one.mass, scores.ranked.mass)
        )
        assert scores.one.exact(1) == scores.ranked.exact(1)
        data.append(record)
    assert len(data) == 80
    summary = {k: [floor(q / len(data)) for q in vals] for k, vals in totals.items()}
    speed = times(r["cpu_ms"] for r in data)
    print(summary, speed, flush=True)
    return dict(
        orders=ORDERS,
        lower_denominator=PRECISION,
        lower=summary,
        cpu_ms=speed,
        safe_groups="all, conditional only",
        records=data,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("presets", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("--key", default="0-3-2-12")
    q = a.parse_args()
    model = json.loads(q.presets.read_bytes())
    active = frozenset(model if isinstance(model, list) else model[q.key])
    stamp = sha256(json.dumps(sorted(active), ensure_ascii=False).encode()).hexdigest()
    result = run(q.root, active)
    q.dest.write_text(json.dumps(dict(profile=q.key, sorted_rules_sha256=stamp, **result)) + "\n")
