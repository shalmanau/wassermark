"""Warm per-list CPU timings. Transform latency excludes model construction."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np

from controls import (
    BestTransitions, Controls, assign, assignment_score, field_statistic,
    first_match, lsh, transition_table,
)
from geometry import test
from prepare import MiniLM, load
from wassermark.semantic import detect_order, positional_z, watermark_order


def timing(fn, items, rounds=1):
    for x in items[:3]:
        fn(x)
    cpu = []
    wall = []
    for _ in range(rounds):
        for row in items:
            t0, c0 = perf_counter_ns(), process_time_ns()
            fn(row)
            c1, t1 = process_time_ns(), perf_counter_ns()
            cpu.append((c1 - c0) / 1e6)
            wall.append((t1 - t0) / 1e6)
    return {
        "calls": len(wall),
        "wall_median_ms": float(np.median(wall)),
        "wall_p95_ms": float(np.quantile(wall, 0.95)),
        "process_median_ms": float(np.median(cpu)),
        "process_p95_ms": float(np.quantile(cpu, 0.95)),
    }


def run(data, cache, model):
    encoder = MiniLM(model)
    rows = load(data, "pilot")
    texts = np.array([x["en"] for _, x in rows[:1008]]).reshape(-1, 12)
    x = np.load(cache / "pilot/en.npy")[:1008].reshape(-1, 12, 384)
    setup_start = perf_counter_ns()
    solver = BestTransitions(transition_table(), max_length=12)
    setup_ms = (perf_counter_ns() - setup_start) / 1e6
    ctrl = Controls(2027, 384, solver)
    g = ctrl.g
    rng = np.random.default_rng(12873)
    cpu_name = platform.processor()
    linux = Path("/proc/cpuinfo")
    if linux.exists():
        cpu_name = next((
            line.split(":", 1)[-1].strip()
            for line in linux.read_text().splitlines() if line.startswith("model name")
        ), cpu_name)

    def encode(block):
        return np.stack([encoder.encode(text) for text in block])

    error = float(np.max(np.abs(encode(texts[0][::-1]) - x[0][::-1])))
    if error > 1e-6:
        raise ValueError(f"Order-dependent encoding, max discrepancy {error}")
    output = {
        "processor": cpu_name, "threads": 1, "batch": 1, "device": "CPU",
        "lists": len(x), "n": 12, "warmup": 3,
        "max_reverse_encoding_error_first_list": error,
        "dp_setup_wall_ms": setup_ms, "encode": timing(encode, texts),
    }

    def greedy(row):
        return first_match(*lsh(row, ctrl.planes), solver.table)

    def optimal(row):
        cells = lsh(row, ctrl.planes)[0][None, :]
        return solver.orders(cells)[0]

    def count(row):
        cells = lsh(row, ctrl.planes)[0]
        return solver.table[cells[:-1], cells[1:]].sum()

    mark = {
        "raw": lambda y: watermark_order(y, g, whiten=False),
        "whiten": lambda y: watermark_order(y, g),
        "assign": lambda y: assign(y, ctrl.directions),
        "first": greedy, "optimal": optimal,
    }
    detect = {
        "raw": lambda y: detect_order(y, g, whiten=False),
        "whiten": lambda y: detect_order(y, g),
        "assign": lambda y: assignment_score(y.astype(float), ctrl.directions),
        "trend": lambda y: positional_z(y, g),
        "transitions": count, "field": lambda y: field_statistic(y, g).z_score,
        "mc_raw": lambda y: test(y, g, 0, rng),
        "mc_half": lambda y: test(y, g, 0.5, rng),
    }
    output["embed"] = {name: timing(fn, x, 3) for name, fn in mark.items()}
    output["detect_unmarked"] = {name: timing(fn, x, 3) for name, fn in detect.items()}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(run(args.data, args.cache, args.model), indent=2) + "\n")
