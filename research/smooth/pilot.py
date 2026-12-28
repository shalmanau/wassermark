"""H5b val-only profile selection, using exactly the H5a masks and backgrounds."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from wassermark.assignment import assign_items, calibrated_pvalue, slot_scores
from wassermark.smooth import PROFILES, smooth_key, smooth_log, smooth_reference


N = 12
COUNT = 84
SEEDS = (2027, 2039, 2053)
ALPHAS = (0.01, 0.001)
LABELS = ("en", "de", "fr", "alt", "delete", "de_delete", "shuffle", "adj", "de_adj")


def edits():
    rng = np.random.default_rng(27012)
    masks = [rng.permutation(N)[:3] for _ in range(COUNT)]
    shuffles = [rng.permutation(N) for _ in range(COUNT)]
    eligible = [
        ix for ix in combinations(range(N - 1), 3) if min(np.diff(ix)) > 1
    ]
    rng = np.random.default_rng(81223)
    swaps = []
    for _ in range(COUNT):
        choice = eligible[rng.integers(len(eligible))]
        perm = np.arange(N)
        for j in choice:
            perm[j], perm[j + 1] = perm[j + 1], perm[j]
        swaps.append(perm)
    return masks, shuffles, swaps


def check_null(ref, profile):
    sample = smooth_reference(9, N, profile, draws=60_000, seed=80971)
    p = calibrated_pvalue(sample, ref)
    result = {}
    for alpha in ALPHAS:
        observed = float(np.mean(p <= alpha))
        se = (alpha * (1 - alpha) * (1 / len(sample) + 1 / len(ref))) ** 0.5
        result[alpha] = {
            "hits": int((p <= alpha).sum()), "draws": len(sample),
            "reference": len(ref), "rate": observed, "z": (observed - alpha) / se,
        }
    return result


def run_profile(data, profile):
    masks, shuffles, swaps = edits()
    start = perf_counter()
    refs = {m: smooth_reference(m, N, profile) for m in (9, 12)}
    out = {
        "reference_wall_seconds": perf_counter() - start,
        "null": check_null(refs[9], profile),
        "results": {},
    }
    out["valid_null"] = all(abs(row["z"]) < 5 for row in out["null"].values())
    if not out["valid_null"]:
        return out
    detect_ms = []
    generation_ms = []
    identity = np.arange(N)
    for seed in SEEDS:
        key = smooth_key(seed, N, 384, profile)
        draws = []
        for x in data["en"]:
            start = process_time()
            order = assign_items(x, key)
            generation_ms.append((process_time() - start) * 1e3)
            assert order is not None and np.array_equal(np.sort(order), identity)
            draws.append(order)
        scores = {}
        for label in LABELS:
            field = {"delete": "en", "de_delete": "de", "shuffle": "en",
                     "adj": "en", "de_adj": "de"}.get(label, label)
            x = data[field]
            p = np.zeros((COUNT, 2))
            for i, ids in enumerate(draws):
                for kind, perm in enumerate((identity, ids)):
                    if label.endswith("delete"):
                        perm = perm[~np.isin(perm, masks[i])]
                    elif label.endswith("adj"):
                        perm = perm[swaps[i]]
                    elif label == "shuffle":
                        perm = perm[shuffles[i]]
                    observed = x[i, perm]
                    start = process_time()
                    s = slot_scores(observed, key)
                    assert s is not None
                    log_e = smooth_log(s, profile)
                    p[i, kind] = calibrated_pvalue(log_e, refs[len(observed)])
                    if label == "en" and kind == 1:
                        detect_ms.append((process_time() - start) * 1e3)
            scores[label] = {
                alpha: {"tp": int((p[:, 1] <= alpha).sum()), "fp": int((p[:, 0] <= alpha).sum())}
                for alpha in ALPHAS
            }
        out["results"][seed] = scores
        print(profile, seed, {s: v[0.01]["tp"] for s, v in scores.items()}, flush=True)
    out["embed_median_cpu_ms"] = float(np.median(generation_ms))
    out["detect_median_cpu_ms"] = float(np.median(detect_ms))
    out["detect_p95_cpu_ms"] = float(np.quantile(detect_ms, 0.95))
    return out


def check_baseline(rows, h5a):
    for entry in h5a["results"]:
        actual = rows[entry["seed"]][entry["condition"]]
        for alpha in ALPHAS:
            expected = entry["results"]["W_dp"][str(alpha)]
            if actual[alpha] != expected:
                raise AssertionError((entry["seed"], entry["condition"], actual[alpha], expected))


def choose(profiles):
    def hits(name, condition, which="tp"):
        return np.array([profiles[name]["results"][s][condition][0.01][which] for s in SEEDS])

    candidates = {}
    for name in PROFILES[1:]:
        if not profiles[name]["valid_null"]:
            candidates[name] = {"passed": False, "failures": ["null"]}
            continue
        de = hits(name, "de_delete")
        difference = de - hits("iid", "de_delete")
        adj = hits(name, "de_adj")
        tests = {
            "mean_de_drop_gain": difference.mean() / COUNT >= 0.05,
            "positive_keys": (difference > 0).sum() >= 2,
            "primary_de_drop_gain": difference[0] >= 4,
            "en": hits(name, "en")[0] >= 82,
            "de": hits(name, "de")[0] >= 76,
            "delete": hits(name, "delete")[0] >= hits("iid", "delete")[0] - 4,
            "shuffle": hits(name, "shuffle")[0] <= 8,
            "adj": (adj - hits("iid", "de_adj")).mean() / COUNT >= -0.05,
            "fpr": hits(name, "de_delete", "fp").mean() / COUNT <= 0.03,
            "speed": profiles[name]["detect_median_cpu_ms"] <= 10,
        }
        candidates[name] = {
            "passed": all(tests.values()), "failures": [k for k, v in tests.items() if not v],
            "de_delete_mean_tpr": float(de.mean() / COUNT),
            "de_adj_mean_tpr": float(adj.mean() / COUNT),
            "gain_by_seed_counts": difference.tolist(),
            "mean_gain": float(difference.mean() / COUNT),
        }
    eligible = [name for name, row in candidates.items() if row["passed"]]
    selected = max(
        eligible, key=lambda x: (candidates[x]["de_delete_mean_tpr"], candidates[x]["de_adj_mean_tpr"]),
        default="iid",
    )
    return {"selected": selected, "candidates": candidates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="directory with prepared pilot arrays")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = {
        name: np.load(args.cache / f"{name}.npy")[:N * COUNT].reshape(COUNT, N, 384)
        for name in ("en", "de", "fr", "alt")
    }
    profiles = {name: run_profile(data, name) for name in PROFILES}
    h5a = Path(__file__).resolve().parents[1] / "assignment/pilot.json"
    check_baseline(profiles["iid"]["results"], json.loads(h5a.read_text()))
    report = {
        "purpose": "exploratory pilot only", "n_lists": COUNT, "n_slots": N,
        "replicated_h5a_iid_counts": True, "profiles": profiles,
        "selection": choose(profiles),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["selection"])
