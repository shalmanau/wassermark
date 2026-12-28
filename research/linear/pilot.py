"""H5e Multi30K validation-only comparison on the exact H5b assignments."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter, process_time_ns

import numpy as np
from scipy.special import ndtr

from research.smooth.pilot import ALPHAS, COUNT, LABELS, N, SEEDS, edits
from wassermark.assignment import assign_items, calibrated_pvalue, slot_scores
from wassermark.evaluation import paired_delta, rate
from wassermark.linear import normalize_weights, score, slot_probabilities, weights
from wassermark.smooth import smooth_covariance, smooth_key, smooth_log, smooth_reference

HERE = Path(__file__).parent
METHODS = ("linear", "diag", "dp", "prior")


def load_pilot(path):
    rows = {}
    for label in ("en", "de", "fr", "alt"):
        x = np.load(path / f"{label}.npy", allow_pickle=False)[:COUNT * N]
        if x.shape != (COUNT * N, 384) or not np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-5):
            raise ValueError("need the frozen 84 Multi30K validation lists")
        rows[label] = x.reshape(COUNT, N, 384)
    return rows


def observe(texts, key, permutations, masks, label):
    omitted, shuffle, swaps = masks
    data = {"delete": "en", "de_delete": "de", "shuffle": "en", "adj": "en", "de_adj": "de"}
    rows = texts[data.get(label, label)]
    m = N - 3 if label.endswith("delete") else N
    scores = np.zeros((COUNT, 2, m, N))
    ok = np.zeros((COUNT, 2), dtype=bool)
    timing_inputs = []
    for i, marked in enumerate(permutations):
        for col, ids in enumerate((np.arange(N), marked)):
            if ids is None:
                continue
            if label.endswith("delete"):
                ids = ids[~np.isin(ids, omitted[i])]
            elif label.endswith("adj"):
                ids = ids[swaps[i]]
            elif label == "shuffle":
                ids = ids[shuffle[i]]
            x = rows[i, ids]
            s = slot_scores(x, key)
            if s is None:
                continue
            scores[i, col] = s
            ok[i, col] = True
            if col == 1 and label == "de_delete":
                timing_inputs.append((x, s))
    return scores, ok, timing_inputs


def compare(scores, valid, profile, reference):
    m = scores.shape[-2]
    divisor = math.sqrt(m - (profile == "ma1"))
    prior = normalize_weights(slot_probabilities(m, N), smooth_covariance(N, profile))
    p = {
        "linear": ndtr(-score(scores, profile)),
        "diag": ndtr(-np.trace(scores, axis1=-2, axis2=-1) / divisor),
        "dp": calibrated_pvalue(smooth_log(scores, profile), reference),
        "prior": ndtr(-np.einsum("...ij,ij->...", scores, prior)),
    }
    for result in p.values():
        result[~valid] = 1.0
    if profile == "iid":
        np.testing.assert_allclose(p["linear"], p["prior"], atol=1e-10)
        if m == N:
            np.testing.assert_allclose(p["linear"], p["diag"], atol=1e-10)
    return p


def profile_time(inputs, key, profile, reference):
    """CPU process time in milliseconds. One observed table per call."""
    rows = []
    for cycle in range(6):
        for x, s in inputs:
            t = process_time_ns()
            score(s, profile)
            a = process_time_ns()
            smooth_log(s, profile)
            b = process_time_ns()
            ndtr(-score(slot_scores(x, key), profile))
            c = process_time_ns()
            calibrated_pvalue(smooth_log(slot_scores(x, key), profile), reference)
            d = process_time_ns()
            if cycle:
                rows.append([a - t, b - a, c - b, d - c])
    times = np.asarray(rows, dtype=float) / 1e6
    names = ("linear_stat", "dp_stat", "linear_with_projection_and_p", "dp_with_projection_and_p")
    return {
        name: {
            "median_ms": float(np.median(v)), "q95_ms": float(np.quantile(v, 0.95)),
            "calls": len(v), "independent_lists": len(inputs),
        }
        for name, v in zip(names, times.T, strict=True)
    }


def summarize(store):
    rows = {}
    for condition in LABELS:
        rows[condition] = {}
        for alpha in ALPHAS:
            avg = {}
            for method in METHODS:
                x = np.stack([store[seed, condition][method] <= alpha for seed in SEEDS])
                avg[method] = {"tpr": float(x[:, :, 1].mean()), "fpr": float(x[:, :, 0].mean())}
                if method != "linear" and condition == "de_delete":
                    a = np.stack([store[seed, condition]["linear"] <= alpha for seed in SEEDS])
                    ids = np.tile(np.arange(COUNT), len(SEEDS))
                    avg[method]["linear_minus_this_tpr"] = paired_delta(
                        a[:, :, 1].ravel(), x[:, :, 1].ravel(), ids
                    )
            rows[condition][str(alpha)] = avg
    return rows


def evaluate(texts, profile, baseline):
    masks = edits()
    start = perf_counter()
    for m in (9, 12):
        weights(m, N, profile)
    prep_linear = perf_counter() - start
    start = perf_counter()
    refs = {m: smooth_reference(m, N, profile, draws=19999, seed=37001) for m in (9, 12)}
    prep_dp = perf_counter() - start
    counts, decisions = {}, {}
    for seed in SEEDS:
        key = smooth_key(seed, N, 384, profile)
        perms = [assign_items(x, key) for x in texts["en"]]
        assert all(p is None or np.array_equal(np.sort(p), np.arange(N)) for p in perms)
        counts[str(seed)] = {}
        for label in LABELS:
            matrices, ok, timed = observe(texts, key, perms, masks, label)
            ref = refs[matrices.shape[-2]]
            p_values = compare(matrices, ok, profile, ref)
            decisions[seed, label] = p_values
            counted = {}
            for alpha in ALPHAS:
                counted[str(alpha)] = {
                    method: {"tp": int((p[:, 1] <= alpha).sum()), "fp": int((p[:, 0] <= alpha).sum())}
                    for method, p in p_values.items()
                }
                expected = baseline["results"][str(seed)][label][str(alpha)]
                if counted[str(alpha)]["dp"] != expected:
                    raise ValueError("the H5b reference counts changed")
            counted["skipped_negative"] = int((~ok[:, 0]).sum())
            counted["skipped_positive"] = int((~ok[:, 1]).sum())
            counts[str(seed)][label] = counted
            if seed == SEEDS[0] and label == "de_delete":
                timing = profile_time(timed, key, profile, ref)
        print(profile, seed, counts[str(seed)]["de_delete"]["0.01"], flush=True)
    averages = summarize(decisions)
    first = counts[str(SEEDS[0])]["de_delete"]["0.01"]
    point = averages["de_delete"]["0.01"]
    gate = {
        "mean_tpr": point["linear"]["tpr"] >= 0.30,
        "gain_diagonal": point["diag"]["linear_minus_this_tpr"]["delta"] >= 0.15,
        "first_key_gain": (first["linear"]["tp"] - first["diag"]["tp"]) / COUNT >= 0.10,
        "mean_fpr": point["linear"]["fpr"] <= 0.03,
        "shuffle": averages["shuffle"]["0.01"]["linear"]["tpr"] <= 0.10,
        "speed": timing["linear_stat"]["median_ms"] * 2 <= timing["dp_stat"]["median_ms"],
    }
    return {
        "gate": gate, "eligible": all(gate.values()),
        "within_five_points_of_dp": point["dp"]["linear_minus_this_tpr"]["delta"] >= -0.05,
        "means": averages, "by_seed": counts, "cpu_time": timing,
        "linear_wall_precompute_seconds": prep_linear, "dp_wall_precompute_seconds": prep_dp,
    }


def run(path, check_path):
    if not json.loads(check_path.read_text())["passed"]:
        raise ValueError("first verify the null and the mean on synthetic data")
    data = load_pilot(path)
    old = json.loads((HERE.parent / "smooth" / "pilot.json").read_text())["profiles"]
    return {
        "n": COUNT, "seeds": SEEDS, "intervals": [rate(i, COUNT) for i in range(COUNT + 1)],
        "profiles": {p: evaluate(data, p, old[p]) for p in ("iid", "ma1")},
        "replicated_h5b_counts": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--check", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.cache, args.check)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for tag, row in result["profiles"].items():
        print(tag, "eligible", row["eligible"], row["gate"], row["means"]["de_delete"]["0.01"])
