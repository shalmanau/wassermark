"""Benchmark all-position lower bounds against independently sampled full reads."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns, process_time_ns

from research.invariant194.pilot import distortions
from research.rank201.observe import Project
from wassermark.meaning_text import _pieces

from .project import local


def documents(root):
    for series in ("coverage", "holdout"):
        with (root / f"{series}.jsonl").open(encoding="utf-8") as file:
            for line in file:
                x = json.loads(line)
                yield series, x["id"], x["text"]


def sampled(text, key, active, n):
    p = _pieces(text)
    reference = Project(p, active).value()
    same = [0, 0, 0]
    seen = 0
    for j, w in distortions(p, key, n):
        a, b = p.starts[j], p.ends[j]
        for kind, s in enumerate(("", w, w + " " + text[a:b])):
            edited = text[:a] + s + text[b:]
            same[kind] += Project(_pieces(edited), active).value() == reference
        seen += 1
    assert seen == n
    return same


def times(values):
    seq = sorted(values)
    return dict(
        median=round(median(seq), 3),
        max=round(max(seq), 3),
        p95=round(seq[(95 * len(seq) - 1) // 100], 3),
    )


def run(root, active, n):
    rows = []
    for group, did, text in documents(root):
        wall = perf_counter_ns()
        start = process_time_ns()
        result = local(text, active)
        elapsed = (process_time_ns() - start) / 1e6
        delay = (perf_counter_ns() - wall) / 1e6
        rows.append(
            dict(
                group=group,
                id=did,
                tokens=len(_pieces(text).tokens),
                singles=result.singletons,
                total=result.total,
                same=result.same,
                rates=[round(q, 10) for q in result.rates],
                cpu_ms=round(elapsed, 4),
                wall_ms=round(delay, 4),
            )
        )
    assert len({r["id"] for r in rows}) == len(rows) == 80
    print(
        "CPU",
        times(r["cpu_ms"] for r in rows),
        "wall",
        times(r["wall_ms"] for r in rows),
        flush=True,
    )
    for row, (group, did, text) in zip(rows, documents(root), strict=True):
        assert row["id"] == did and row["group"] == group
        row["sample"] = sampled(text, did, active, n)

    def sums(field):
        return [sum(col) for col in zip(*(q[field] for q in rows))]

    by_type = [mean(col) for col in zip(*(q["rates"] for q in rows))]
    estimate = [v / n / len(rows) for v in sums("sample")]
    result = dict(
        documents=len(rows),
        tokens=sum(q["tokens"] for q in rows),
        singletons=sum(q["singles"] for q in rows),
        total=sums("total"),
        same=sums("same"),
        average=round(mean(by_type), 8),
        rates=[round(q, 8) for q in by_type],
        sample_positions=n,
        sampled=sums("sample"),
        sampled_rates=[round(q, 8) for q in estimate],
        cpu_ms=times(q["cpu_ms"] for q in rows),
        wall_ms=times(q["wall_ms"] for q in rows),
    )
    print(result, flush=True)
    return dict(summary=result, records=rows)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("presets", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("--key", default="0-3-2-12")
    a.add_argument("--n", type=int, default=8)
    q = a.parse_args()
    model = json.loads(q.presets.read_bytes())
    active = frozenset(model if isinstance(model, list) else model[q.key])
    stamp = sha256(json.dumps(sorted(active), ensure_ascii=False).encode()).hexdigest()
    result = run(q.root, active, q.n)
    q.dest.write_text(
        json.dumps(
            dict(
                profile=q.key,
                rules=len(active),
                sorted_rules_sha256=stamp,
                order=["delete", "replace", "insert"],
                **result,
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
