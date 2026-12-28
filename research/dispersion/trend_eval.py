"""Small H4.4 pilot and disjoint ASSET evaluation with frozen settings."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.special import ndtr

from research.dispersion.trend import ALL, METHODS, detect, direction, encode, weights
from wassermark.evaluation import holm_adjust, mcnemar_exact, paired_delta, rank_auc, rate
from wassermark.semantic import order_projection

SEEDS = (42, 1729, 2026)
BUDGETS = (1, 2, 4)
ALPHAS = (0.01, 0.001)
CONDITIONS = ("en", "de", "en_drop", "de_drop", "shuffle")


def edits(n):
    rng = np.random.default_rng(240414)
    keep = np.ones((n, 12), dtype=bool)
    for row in keep:
        row[rng.choice(12, 3, replace=False)] = False
    rng = np.random.default_rng(240415)
    shuffle = np.stack([rng.permutation(12) for _ in range(n)])
    return keep, shuffle


def condition_rows(x, translated, keep, shuffle):
    return {
        "en": x,
        "de": translated,
        "en_drop": x[keep],
        "de_drop": translated[keep],
        "shuffle": x[shuffle],
    }


def evaluate(pool, de, key, method, keep, shuffle):
    n = len(pool)
    pos = np.ones((n, len(CONDITIONS)))
    neg = np.ones_like(pos)
    abstain = np.zeros_like(pos, dtype=np.int64)
    selected = []
    for i, x in enumerate(pool):
        mark = encode(x, key, method)
        if not np.array_equal(np.sort(mark.order), np.arange(len(x))):
            raise AssertionError("an item was lost or repeated")
        if np.any((mark.variants < 0) | (mark.variants >= x.shape[1])):
            raise AssertionError("selected a variant outside the pool")
        selected.append(mark.variants)
        marked = condition_rows(
            mark.apply(x), mark.apply(de[i]), keep[i, mark.order], shuffle[i]
        )
        clean = condition_rows(x[:, 0], de[i, :, 0], keep[i], shuffle[i])
        for j, condition in enumerate(CONDITIONS):
            pos[i, j], a = detect(marked[condition], key, method)
            neg[i, j], b = detect(clean[condition], key, method)
            abstain[i, j] = int(not a) + int(not b)
    return pos, neg, abstain, np.stack(selected)


def profile(pool, key, method):
    """Measure selector and detector only. Use seed 42, K=4, one list at a time."""
    raw = []
    for x in list(pool[:5]) + list(pool):
        start = perf_counter_ns()
        mark = encode(x, key, method)
        selected = perf_counter_ns()
        marked = mark.apply(x)
        before = perf_counter_ns()
        detect(marked, key, method)
        raw.append((selected - start, perf_counter_ns() - before))
    data = np.array(raw[5:]) / 1e6
    return {
        kind: {"median_ms": float(np.median(col)), "q95_ms": float(np.quantile(col, 0.95))}
        for kind, col in zip(("selection", "detection"), data.T, strict=True)
    }


def conditional_fpr(original, de, keep):
    """Conditional order-only check for the analytical threshold of trend.

    For a fixed key and fixed set, permutations are independent new orderings
    only. One set of orderings per source is shared across keys and languages.
    """
    result = {}
    for deleted in (False, True):
        m = 9 if deleted else 12
        rng = np.random.default_rng(240416 + m)
        probs = {}
        for i in range(len(original)):
            permutations = rng.random((9999, m)).argsort(axis=1)
            for lang, array in (("en", original), ("de", de)):
                rows = array[i, :, 0]
                if deleted:
                    rows = rows[keep[i]]
                for seed in SEEDS:
                    g = direction(seed, m, rows.shape[-1], "trend")
                    z, _ = order_projection(rows, g)
                    if z is None:
                        p = np.ones(len(permutations))
                    else:
                        p = ndtr(-(z[permutations] @ weights(m)))
                    for alpha in ALPHAS:
                        label = f"{lang}/n={m}/seed={seed}/alpha={alpha}"
                        probs.setdefault(label, []).append(float(np.mean(p <= alpha)))
        for label, values in probs.items():
            result[label] = {
                "mean_over_lists": float(np.mean(values)),
                "q95_over_lists": float(np.quantile(values, 0.95)),
                "n_lists": len(values),
                "orders_per_list": 9999,
            }
    return result


def summarize(records, k, method):
    rows = [r for r in records if r["k"] == k and r["method"] == method]
    return {
        condition: {
            str(alpha): {
                name: float(np.mean([
                    row["metrics"][condition][str(alpha)][field] / row["n"]
                    for row in rows
                ]))
                for name, field in (("tpr", "tp"), ("fpr", "fp"))
            }
            for alpha in ALPHAS
        }
        for condition in CONDITIONS
    }


def paired_tests(positive, n):
    """Predeclared secondary comparisons on DE with three items deleted."""
    j = CONDITIONS.index("de_drop")
    tests = {}
    for a, b in (("trend", "raw"), ("gaps", "inversions"), ("inversions", "h1")):
        primary_a = positive[4, SEEDS[0], a][:, j] <= 0.01
        primary_b = positive[4, SEEDS[0], b][:, j] <= 0.01
        pooled = [
            np.concatenate([positive[4, seed, m][:, j] <= 0.01 for seed in SEEDS])
            for m in (a, b)
        ]
        tests[f"{a}_minus_{b}"] = {
            "mcnemar_seed42": mcnemar_exact(primary_a, primary_b, range(n)),
            "over_fixed_seeds": paired_delta(*pooled, np.tile(np.arange(n), len(SEEDS))),
        }
    adjusted = holm_adjust([row["mcnemar_seed42"]["p"] for row in tests.values()])
    for row, p in zip(tests.values(), adjusted, strict=True):
        row["mcnemar_seed42"]["p_holm_three_tests"] = float(p)
    return tests


def run(original, de, *, independent=False, metadata=None):
    n = len(original)
    if n != (100 if independent else 40):
        raise ValueError("unexpected number of ASSET lists")
    if any(
        x.shape != (n, 12, 4, 384) or not np.allclose(np.linalg.norm(x, axis=-1), 1.0, atol=1e-5)
        for x in (original, de)
    ):
        raise ValueError("requires aligned L2-normalized ASSET variants")
    keep, shuffle = edits(n)
    records, positives, selected = [], {}, {}
    methods = ALL if independent else METHODS
    for k in BUDGETS:
        for seed in SEEDS:
            print("budget", k, "seed", seed, flush=True)
            for method in methods:
                key = direction(seed, 12, original.shape[-1], method)
                pos, neg, abstain, variants = evaluate(
                    original[:, :, :k], de[:, :, :k], key, method, keep, shuffle
                )
                selected[k, seed, method] = variants
                positives[k, seed, method] = pos
                if method == "h1":
                    h1_neg = neg
                if method in ("gaps", "initial_inversions", "raw_inversions"):
                    np.testing.assert_array_equal(neg, h1_neg)
                if method == "inversions":
                    np.testing.assert_array_equal(variants, selected[k, seed, "trend"])
                metrics = {}
                for j, c in enumerate(CONDITIONS):
                    metrics[c] = {
                        "auroc": rank_auc(-pos[:, j], -neg[:, j]),
                        "abstain_out_of_2n": int(abstain[:, j].sum()),
                        **{
                            str(alpha): {
                                "tp": int((pos[:, j] <= alpha).sum()),
                                "fp": int((neg[:, j] <= alpha).sum()),
                            }
                            for alpha in ALPHAS
                        },
                    }
                records.append({
                    "k": k, "seed": seed, "method": method, "n": n,
                    "changed_from_first": float((variants != 0).mean()),
                    "metrics": metrics,
                })
    avg = {str(k): {method: summarize(records, k, method) for method in methods} for k in BUDGETS}
    comparison = {}
    for method in methods:
        if method == "trend":
            continue
        j = CONDITIONS.index("de_drop")
        a, b = [
            np.concatenate([positives[4, seed, name][:, j] <= 0.01 for seed in SEEDS])
            for name in ("trend", method)
        ]
        comparison[method] = paired_delta(a, b, np.tile(np.arange(n), len(SEEDS)))
    main = avg["4"]["trend"]
    raw = avg["4"]["raw"]
    primary = main["de_drop"]["0.01"]
    comparator = raw["de_drop"]["0.01"]
    changed = np.mean([
        selected[4, seed, "trend"] != selected[4, seed, "initial"] for seed in SEEDS
    ])
    decision = (
        main["de"]["0.01"]["tpr"] >= 0.65
        and primary["tpr"] >= 0.5
        and main["shuffle"]["0.01"]["tpr"] <= 0.10
        and primary["tpr"] >= comparator["tpr"] - 0.10
    )
    output = {
        "independent_from_h4_1": independent,
        "shape": list(original.shape),
        "nominal_rates_use_random_key_null": True,
        "pilot_gate" if not independent else "test_tpr_gate": (
            decision if not independent else (
                comparison["raw"]["delta"] >= 0.05
                and comparison["raw"]["lo"] > 0
                and abs(primary["fpr"] - comparator["fpr"]) <= 0.02
            )
        ),
        "changed_from_initial": float(changed),
        "primary_trend_minus_baseline_tpr": comparison,
        "means": avg,
        "by_seed": records,
        "intervals_by_count": [rate(i, n) for i in range(n + 1)],
        "features_sha256": {
            lang: hashlib.sha256(x.tobytes()).hexdigest() for lang, x in (("en", original), ("de", de))
        },
    }
    if independent:
        from research.dispersion.trend_quality import quality

        output["paired_tests"] = paired_tests(positives, n)
        output["conditional_order_fpr"] = conditional_fpr(original, de, keep)
        output["quality"] = quality(original, selected, metadata)
        output["timing"] = {
            method: profile(original, direction(42, 12, 384, method), method)
            for method in methods
        }
        gap = output["paired_tests"]["gaps_minus_inversions"]["over_fixed_seeds"]
        output["secondary_gate"] = (
            gap["delta"] >= 0.05 and gap["lo"] > 0
            and output["quality"]["4"]["gaps"]["within_quality_limits"]
        )
        timing = output["timing"]["trend"]
        output["test_quality_and_time_gate"] = (
            output["quality"]["4"]["trend"]["within_quality_limits"]
            and timing["selection"]["median_ms"] < 50
            and timing["detection"]["median_ms"] < 5
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    with np.load(args.asset, allow_pickle=False) as data:
        meta = {k: data[k] for k in ("source", "f1", "numbers", "ids")} if args.independent else None
        study = run(data["en"], data["de"], independent=args.independent, metadata=meta)
    args.output.write_text(json.dumps(study, indent=2) + "\n")
    print("gate", study.get("pilot_gate", study.get("test_tpr_gate")))
    for k, controls in study["means"].items():
        for label, rows in controls.items():
            print(k, label, [round(v["0.01"]["tpr"], 3) for v in rows.values()])
