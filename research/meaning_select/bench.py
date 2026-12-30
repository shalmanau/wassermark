"""Reproduce the interval-selection pilot. No language model or source text."""
from __future__ import annotations

import json
import math
from pathlib import Path
import platform
from random import Random
from statistics import median, mean
from time import perf_counter_ns, process_time_ns

from wassermark.meaning_select import Choice, capacity, select, _edges, _linear, _restricted
from wassermark.word_payload import BinaryBasis, _indices

SEEDS = (88011, 88029, 88043)
PRICES = (.1, .5, 1., 2., 3.)
# name, groups, noninitial options per group, width, interval length, local rank
CASES = (
    ("primary", 40, 3, 24, 1, None),
    ("binary", 32, 1, 30, 1, None),
    ("quaternary", 16, 3, 31, 1, None),
    ("adjacent", 44, 1, 29, 2, None),
    ("many_options", 16, 15, 24, 1, None),
    ("deficit", 32, 3, 48, 1, None),
    ("wide", 150, 4, 100, 1, None),
    ("stress_disjoint", 2000, 1, 300, 1, None),
    ("stress_grouped", 500, 4, 300, 1, None),
    ("stress_dense", 200, 10, 300, 1, None),
    ("stress_local", 200, 10, 300, 1, 6),
    ("stress_overlap", 2000, 1, 300, 3, None),
)


def generate(spec, seed, rep=0):
    name, groups, options, width, length, local = spec
    rng = Random(seed + 997 * rep + 100_000 * CASES.index(spec))
    choices = []
    for i in range(groups):
        if local:
            columns = [rng.getrandbits(width) for _ in range(local)]
            symbols = rng.sample(range(1, 1 << local), options)
        for j in range(options):
            if local:
                delta = 0
                for bit in _indices(symbols[j]):
                    delta ^= columns[bit]
            else:
                delta = rng.getrandbits(width)
            choices.append(Choice(i, i + length, delta, rng.choice(PRICES)))
    random_target = rng.getrandbits(width)
    planted = 0
    for i in range(0, groups, length):
        j = rng.randrange(options + 1)
        if j != options:
            planted ^= choices[i * options + j].delta
    rng.shuffle(choices)
    return choices, random_target, planted


def check(choices, indices, target, width):
    if indices is None:
        return None
    delta = 0
    end = -1
    for j in sorted(indices, key=lambda x: choices[x].start):
        c = choices[j]
        assert c.start >= end
        end = c.end
        delta ^= c.delta
    assert delta % (1 << width) == target
    return dict(n=len(indices), cost=math.fsum(choices[j].cost for j in indices))


def baseline(choices, target, width, kind):
    rows = _edges(choices, width)
    basis = BinaryBasis()
    for c in rows:
        basis.add(c.delta, c.index)
    if kind == "single":
        result = _linear(rows, target, basis.rank, first_only=True)
    else:
        result = _restricted(rows, target, basis.rank)
    return tuple(_indices(result[1])) if result else None


def measure(choices, target, width, method):
    t = perf_counter_ns()
    u = process_time_ns()
    indices = (select(choices, target, width) if method == "select"
               else baseline(choices, target, width, method))
    cpu, wall = (process_time_ns() - u) / 1e6, (perf_counter_ns() - t) / 1e6
    out = check(choices, indices, target, width)
    return dict(ok=out is not None, wall_ms=wall, cpu_ms=cpu, **(out or {}))


def summary(rows):
    vals = [r for r in rows if r["ok"]]
    wall = sorted(r["wall_ms"] for r in rows)
    return dict(ok=len(vals), attempts=len(rows),
                mean_cost=mean(r["cost"] for r in vals) if vals else None,
                mean_changes=mean(r["n"] for r in vals) if vals else None,
                wall_median_ms=median(wall), wall_p95_ms=wall[math.ceil(.95 * len(wall)) - 1],
                wall_max_ms=wall[-1], cpu_median_ms=median(r["cpu_ms"] for r in rows))


def run():
    # Warm interpreter without using a timed test instance.
    choices, target, _ = generate(CASES[0], 99123)
    select(choices, target, CASES[0][3])
    output = []
    for case in CASES:
        name, groups, options, width, length, local = case
        for law in ("random", "planted"):
            methods = ["select", "single"]
            if name in ("primary", "many_options"):
                methods.append("prefix")
            records = []
            for seed in SEEDS:
                for rep in range(10 if name == "primary" and law == "random" else 1):
                    choices, random_target, planted = generate(case, seed, rep)
                    target = random_target if law == "random" else planted
                    row = {m: measure(choices, target, width, m) for m in methods}
                    records.append(dict(seed=seed, rep=rep, **row))
            stats = {m: summary([r[m] for r in records]) for m in methods}
            for m in methods[1:]:
                pairs = [r for r in records if r[m]["ok"] and r["select"]["ok"]]
                if pairs:
                    stats[m]["common"] = len(pairs)
                    stats[m]["mean_saving"] = mean(
                        r[m]["cost"] - r["select"]["cost"] for r in pairs)
            output.append(dict(name=name, law=law, groups=groups, options=options,
                               bits=width, capacity=capacity(choices), interval=length,
                               local_rank=local, summary=stats, trials=records))
            s = stats["select"]
            print(name, law, s["ok"], s["attempts"], round(s["wall_median_ms"], 1),
                  round(s["wall_max_ms"], 1), flush=True)
    return dict(python=platform.python_version(), machine=platform.machine(), cases=output)


if __name__ == "__main__":
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
