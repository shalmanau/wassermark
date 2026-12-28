"""Measure single-message P3c English selection, including generation of auxiliary directions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import process_time_ns

import numpy as np
from scipy.stats import norm

from research.prose_choice.choice import directions
from research.prose_choice.oracle.matching import match
from research.prose_choice.pilot import load
from research.prose_choice.transfer.data import asset_data
from research.prose_choice.transfer.metric import fit


def choose_one(x, model, seed, rng, threshold, batch=64):
    m, k, d = x.shape
    v = model(x)
    g = rng.standard_normal((batch, m, d))
    g[0] = directions(seed, m, d)
    labels = rng.integers(k, size=(batch, m))
    scores = np.zeros((batch, batch))
    for j in range(m):
        scores += (g[:, j] @ v[j].T)[:, labels[:, j]]
    assignment = match(scores >= threshold * np.sqrt(m), rng.permutation(batch))
    return labels[assignment[0]]


def run(root, asset):
    data, _, _ = asset_data(asset, root)
    models, _ = fit(*data)
    _, vectors, _ = load(root, "en")
    x = vectors[:, :, 1:]
    threshold = norm.isf(.01)
    stats = {}
    for name in ("raw", "transfer", "degree8"):
        times = []
        rng = np.random.default_rng(54130)
        for rep in range(6):
            for example in x:
                start = process_time_ns()
                choice = choose_one(example, models[name], 2027, rng, threshold)
                dt = (process_time_ns() - start) / 1e6
                if choice.shape != (6,) or np.max(choice) > 3 or np.min(choice) < 0:
                    raise ArithmeticError("invalid candidate")
                if rep:
                    times.append(dt)
        stats[name] = {
            "n": len(times), "median_cpu_ms": float(np.median(times)),
            "p95_cpu_ms": float(np.quantile(times, .95)),
        }
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("asset", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.root, args.asset), indent=2) + "\n")
