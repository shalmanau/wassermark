"""H4.2: calibrated tests with shared topical candidate lists on AG News."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research.dispersion.pilot import ALPHAS, SEEDS, choices, gather
from wassermark.dispersion import METHODS, key_for, score
from wassermark.evaluation import empirical_threshold, mcnemar_exact, paired_delta, rank_auc, rate

TOPICS = ("world", "science_technology")
CONDITIONS = ("original", "delete_2")


def statistic_id(method):
    if method in ("anchor_zero", "anchor_mean"):
        return "dispersion"
    if method == "field_joint":
        return "semfield_pl"
    if method == "innovation_residual":
        return "innovation"
    return method


def scores(docs, seed, method):
    g = key_for(seed, docs.shape[-1], docs.shape[1], method)
    return np.array([score(doc, g, method) for doc in docs])


def transform(docs, condition):
    return docs if condition == "original" else np.delete(docs, [3, 9], axis=1)


def evaluate_topic(calibration, candidates, seed, topic):
    # Within each 12 x 4 group, each column is a separate clean list.
    clean = candidates.transpose(0, 2, 1, 3).reshape(-1, 12, candidates.shape[-1])
    summary = []
    hits = {}
    controls = {}
    for method in METHODS:
        stat = statistic_id(method)
        if stat not in controls:
            controls[stat] = {
                "calibration": scores(calibration, seed, stat),
                **{c: scores(transform(clean, c), seed, stat) for c in CONDITIONS},
            }
        ctrl = controls[stat]
        key = key_for(seed, candidates.shape[-1], candidates.shape[1], method)
        selected = choices(candidates, key, method)
        output = gather(candidates, selected)
        for condition in CONDITIONS:
            pos = scores(transform(output, condition), seed, stat)
            neg = ctrl[condition]
            by_alpha = {}
            for alpha in ALPHAS:
                t = empirical_threshold(ctrl["calibration"], alpha)
                h = pos > t
                hits[method, condition, alpha] = h
                by_alpha[str(alpha)] = {
                    "threshold_strict_gt": t,
                    "fpr": rate(np.count_nonzero(neg > t), len(neg)),
                    "tpr": rate(np.count_nonzero(h), len(h)),
                }
            summary.append({
                "topic": topic,
                "method": method,
                "seed": seed,
                "condition": condition,
                "auroc": rank_auc(pos, neg),
                "rates": by_alpha,
            })
    return summary, hits


def evaluate(calibration, test):
    if calibration.shape != (2, 1000, 12, 384) or test.shape != (2, 160, 12, 4, 384):
        raise ValueError("unexpected study size")
    for x in (calibration, test):
        if not np.allclose(np.linalg.norm(x, axis=-1), 1.0, atol=1e-5):
            raise ValueError("expected L2-normalized embeddings")
    records, hits = [], {}
    for seed in SEEDS:
        for i, topic in enumerate(TOPICS):
            print(seed, topic, flush=True)
            rows, outcomes = evaluate_topic(calibration[i], test[i], seed, topic)
            records.extend(rows)
            for key, values in outcomes.items():
                hits.setdefault(key, []).append(values)
    ids = np.tile(np.arange(len(TOPICS) * test.shape[1]), len(SEEDS))
    by_method = {}
    for method in METHODS:
        by_method[method] = {}
        for condition in CONDITIONS:
            rows = [
                r for r in records
                if r["method"] == method and r["condition"] == condition
            ]
            rates = {}
            for alpha in ALPHAS:
                results = [r["rates"][str(alpha)] for r in rows]
                current = {
                    field: float(np.mean([r[field]["estimate"] for r in results]))
                    for field in ("fpr", "tpr")
                }
                if method != "dispersion":
                    primary = np.concatenate(hits["dispersion", condition, alpha])
                    baseline = np.concatenate(hits[method, condition, alpha])
                    current["dispersion_minus_this_tpr"] = paired_delta(primary, baseline, ids)
                    # Exploratory, for primary seed within each topic.
                    current["mcnemar_seed42"] = {
                        topic: mcnemar_exact(
                            hits["dispersion", condition, alpha][i],
                            hits[method, condition, alpha][i],
                            range(test.shape[1]),
                        )
                        for i, topic in enumerate(TOPICS)
                    }
                rates[str(alpha)] = current
            by_method[method][condition] = {
                "rates": rates,
                "auroc": float(np.mean([r["auroc"] for r in rows])),
            }

    gate = by_method["dispersion"]["delete_2"]["rates"]["0.01"]
    best = max(
        by_method[m]["delete_2"]["rates"]["0.01"]["tpr"] for m in ("semfield", "semfield_pl")
    )
    return {
        "gate_h4_2": gate["tpr"] >= 0.5 and gate["tpr"] >= best - 0.05 and gate["fpr"] <= 0.02,
        "means": by_method,
        "by_topic_and_seed": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        result = evaluate(data["calibration"], data["test"])
        result["metadata"] = json.loads(str(data["metadata"]))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("gate_h4_2", result["gate_h4_2"])
    for method, conditions in result["means"].items():
        print(method, [
            tuple(round(item["rates"][str(alpha)][m], 4) for m in ("tpr", "fpr"))
            for item in conditions.values() for alpha in ALPHAS
        ])


if __name__ == "__main__":
    main()
