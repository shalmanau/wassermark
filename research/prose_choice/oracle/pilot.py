"""P3c fixed-reader ceilings and whole-path allocations."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.stats import norm

from research.prose_choice.choice import directions
from research.prose_choice.oracle.matching import all_scores, check_scores, match, path_indices, verify
from research.prose_choice.pilot import FIXED, load
from research.prose_choice.transfer.data import asset_data
from research.prose_choice.transfer.evaluate import B, Observation, select
from research.prose_choice.transfer.metric import fit, normalize


COUNT = 64
REPS = 4
FRESH = (54101, 54107, 54109)
METRICS = ("raw", "transfer", "degree8")
THRESHOLDS = {str(a): norm.isf(a) for a in (.01, .001)}
PATHS = np.array(list(product(range(4), repeat=6)), dtype=int)


def outcomes(en, de, pick):
    i = np.arange(len(en))
    a, b = en[i, pick], de[i, pick]
    return np.column_stack((a, b, a & b)).astype(float)


def evaluate(en, de, candidates, shuffle, null, local, fixed):
    n = 1 if fixed else len(en)
    qual = {}
    timings = []
    for alpha, limit in THRESHOLDS.items():
        a, b = en >= limit, de >= limit
        union = (a[:n] | b[:n]).any(axis=1)
        joint = (a[:n] & b[:n]).any(axis=1)
        t = process_time()
        selected = candidates[match(a[:, candidates], shuffle)]
        timings.append(process_time()-t)
        oracle = candidates[match(a[:, candidates] & b[:, candidates], shuffle)]
        # Keep one row only for the prescribed constant-key experiment.
        record = {
            "ceiling": np.column_stack([a[:n].any(axis=1), b[:n].any(axis=1), joint]),
            "local": outcomes(a, b, local)[:n],
            "control": outcomes(a, b, null)[:n],
            "english_batch": outcomes(a, b, selected)[:n],
            "both_batch": outcomes(a, b, oracle)[:n],
        }
        qual[alpha] = {
            k: np.array([*v.mean(axis=0), float((union.mean()+joint.mean()) / 2)
                         if k == "ceiling" else float(v[:, :2].mean())])
            for k, v in record.items()
        }
    return qual, timings


def article(ix, models, english, german, extra):
    x, xs = english
    y, ys = german
    observations = [Observation.parse(xs, x, {}), Observation.parse(ys, y, extra)]
    tables = [path_indices(obs, PATHS) for obs in observations]
    length = max(t[0].shape[1] for t in tables)
    m, _, d = x.shape
    features = {
        name: (model(x), *(model(o.matrix) for o in observations))
        for name, model in models.items()
    }
    collected = {name: {} for name in models}
    latency = []
    fresh_seeds = []
    for mode in (*FRESH, *FIXED):
        fixed = mode in FIXED
        for rep in range(REPS):
            rng = np.random.default_rng([mode, ix, rep, 54127])
            seeds = rng.integers(1, 2**53, size=COUNT).tolist()
            if fixed:
                seeds[0] = mode
            fresh_seeds.extend(seeds[1:] if fixed else seeds)
            directions_all = np.stack([directions(s, length, d) for s in seeds])
            group = rng.standard_normal((COUNT, m, B, d))
            group[:, :, 0] = directions_all[:, :m]
            reorder = rng.random((COUNT, m, B)).argsort(axis=-1)
            candidates = rng.integers(len(PATHS), size=COUNT)
            null = rng.integers(len(PATHS), size=COUNT)
            row_shuffle = rng.permutation(COUNT)
            # Fixed and fresh methods see exactly the same primary Gaussian arrays.
            for name, model in models.items():
                source, en, de = features[name]
                choices = select(source, group, reorder)
                path_numbers = np.ravel_multi_index(choices.T, [4]*m)
                if not np.array_equal(PATHS[path_numbers], choices):
                    raise ArithmeticError("wrong product ordering")
                matrix_en = all_scores(en, directions_all, tables[0])
                matrix_de = all_scores(de, directions_all, tables[1])
                if mode == FRESH[0] and rep == 0:
                    for obs, score in zip(observations, (matrix_en, matrix_de), strict=True):
                        check_scores(model, obs, PATHS, score, seeds)
                values, times = evaluate(
                    matrix_en, matrix_de, candidates, row_shuffle, null, path_numbers, fixed,
                )
                if not fixed:
                    latency.extend(times)
                collected[name].setdefault(mode, []).append(values)
    return collected, fresh_seeds, latency


def summary(readings, latency):
    n = len(readings)
    order = np.random.default_rng(54111).integers(n, size=(9999, n))

    def estimate(a):
        lower, upper = np.quantile(a[order].mean(axis=1), [.025, .975], axis=0)
        return np.round(np.stack((a.mean(axis=0), lower, upper)), 8).tolist()

    table = {}
    for method in METRICS:
        table[method] = {}
        for label in ("fresh", *FIXED):
            modes = FRESH if label == "fresh" else [label]
            cell = {}
            for threshold in THRESHOLDS:
                vectors = {}
                for criterion in ("ceiling", "local", "control", "english_batch", "both_batch"):
                    source = np.stack([
                        np.stack([item[threshold][criterion] for s in modes for item in row[method][s]])
                        for row in readings
                    ])
                    if label != "fresh" and criterion == "ceiling" and np.any(source != source[:, :1]):
                        raise ArithmeticError("a fixed key has a changing theoretical ceiling")
                    vectors[criterion] = source.mean(axis=1)
                vectors["english_minus_local"] = vectors["english_batch"]-vectors["local"]
                vectors["both_minus_local"] = vectors["both_batch"]-vectors["local"]
                cell[threshold] = {k: estimate(data) for k, data in vectors.items()}
                if threshold == "0.01":
                    cell[threshold]["joint_by_passage"] = {
                        k: np.round(value[:, 2], 8).tolist() for k, value in vectors.items()
                        if k in ("ceiling", "local", "english_batch", "both_batch")
                    }
            table[method][str(label)] = cell
    gate = {}
    for name in METRICS:
        fresh = table[name]["fresh"]["0.01"]
        initial = table[name][str(FIXED[0])]["0.01"]
        gain, low, _ = fresh["english_minus_local"]
        gate[name] = {
            "ceiling_allows_5pct": fresh["ceiling"][0][2] >= .05,
            "practical": (fresh["english_batch"][0][2] >= .05 and gain[2] >= .02 and low[2] > 0
                          and initial["english_minus_local"][0][2] > 0
                          and max(fresh["control"][0][:2]) <= .017),
        }
    return {
        "gate": gate, "paragraphs": n,
        "columns": ["en", "de", "same_path_both", "equal_channel_average"],
        "rows": ["estimate", "95% lower by passage", "95% upper by passage"],
        "fresh_keys_per_passage": COUNT * REPS * len(FRESH),
        "repetitions_per_constant_key": REPS,
        "matching_only_median_ms": float(np.median(latency) * 1000),
        "matching_only_p95_ms": float(np.quantile(latency, .95) * 1000),
        "rates": table,
    }


def run(root, asset, output):
    sanity = verify()
    pairs, _, _ = asset_data(asset, root)
    models, _ = fit(*pairs)
    picked = {name: models[name] for name in METRICS}
    s, v, _ = load(root, "en")
    t, y, _ = load(root, "de")
    with np.load(root / "b_parts.npz", allow_pickle=False) as pieces:
        extra = dict(zip(pieces["texts"], normalize(pieces["vectors"]), strict=True))
    data, time, seeds = [], [], []
    start = process_time()
    for i in range(len(s)):
        detail, keys, latency = article(
            i, picked, (v[i, :, 1:], s[i, :, 1:]), (y[i], t[i]), extra,
        )
        seeds.extend(keys)
        time.extend(latency)
        data.append(detail)
        if i % 4 == 3:
            print("done", i+1, process_time()-start, flush=True)
    if len(set(seeds)) != len(seeds) or set(seeds) & set(FIXED):
        raise ArithmeticError("accidentally reused random keys")
    result = summary(data, time)
    result["verified"] = sanity
    result["research_cpu_s"] = process_time()-start
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["gate"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("asset", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.root, args.asset, args.output)
