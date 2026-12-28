"""H4.1 controls and aligned transformations on a small, uncalibrated pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from wassermark.dispersion import METHODS, analytic_pvalue, key_for, select
from wassermark.evaluation import paired_delta, rank_auc, rate

SEEDS = (42, 1729, 2026)
ALPHAS = (0.01, 0.001)


def choices(pool, key, method):
    return np.stack([select(x, key, method) for x in pool])


def gather(pool, indices):
    return pool[np.arange(len(pool))[:, None], np.arange(pool.shape[1]), indices]


def confidence_for_auc_difference(primary, other):
    """Paired bootstrap of the mean AUC difference, sampling whole lists."""
    d = primary - other
    n = len(d)
    rng = np.random.default_rng(42)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
    values = np.sum((counts @ d) * counts, axis=1)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return {"delta": float(d.mean()), "lo": float(lo), "hi": float(hi), "n_sources": n}


def experiments(pools):
    x = pools["en"]
    n, length, _, dim = x.shape
    if not all(
        a.shape == x.shape and np.allclose(np.linalg.norm(a, axis=-1), 1.0, atol=1e-5)
        for a in pools.values()
    ):
        raise ValueError("all pools must be aligned with L2-normalized embeddings")
    methods = tuple(m for m in METHODS if m != "raw_energy")
    auc_kernels = {lang: {} for lang in pools}
    wins = {lang: {} for lang in pools}
    records = []
    summary = {}
    for method in methods:
        summary[method] = {}
        for seed in SEEDS:
            key = key_for(seed, dim, length, method)
            selected = choices(x, key, method)
            for lang, pool in pools.items():
                marked = gather(pool, selected)
                null = pool[:, :, 0]
                pos = np.array([analytic_pvalue(doc, key, method) for doc in marked])
                neg = np.array([analytic_pvalue(doc, key, method) for doc in null])
                # Small p favours a mark. Average over key seeds *within* a source.
                kernels = (pos[:, None] < neg).astype(float) + 0.5 * (pos[:, None] == neg)
                auc_kernels[lang].setdefault(method, []).append(kernels)
                wins[lang].setdefault(method, []).append(np.diag(kernels))
                records.append({
                    "method": method,
                    "seed": seed,
                    "language": lang,
                    "auroc": rank_auc(-pos, -neg),
                    "paired_win": float(np.diag(kernels).mean()),
                    "analytic": {
                        str(alpha): {
                            "tp": int((pos <= alpha).sum()),
                            "fp": int((neg <= alpha).sum()),
                            "n_positive": n,
                            "n_negative": n,
                        }
                        for alpha in ALPHAS
                    },
                })
        for lang in pools:
            rows = [r for r in records if r["method"] == method and r["language"] == lang]
            auc_kernels[lang][method] = np.mean(auc_kernels[lang][method], axis=0)
            wins[lang][method] = np.mean(wins[lang][method], axis=0)
            summary[method][lang] = {
                "auroc": float(auc_kernels[lang][method].mean()),
                "paired_win": float(wins[lang][method].mean()),
                "analytic": {
                    str(alpha): {
                        m: float(np.mean([r["analytic"][str(alpha)][col] for r in rows]) / n)
                        for m, col in (("tpr", "tp"), ("fpr", "fp"))
                    }
                    for alpha in ALPHAS
                },
            }
    differences = {}
    for lang in pools:
        differences[lang] = {
            method: {
                "auroc": confidence_for_auc_difference(
                    auc_kernels[lang]["dispersion"], auc_kernels[lang][method]
                ),
                "paired_win": paired_delta(
                    wins[lang]["dispersion"], wins[lang][method], range(n)
                ),
            }
            for method in methods if method != "dispersion"
        }
    return {
        "shape": list(x.shape),
        "nominal_rates_use_random_key_null": True,
        "means": summary,
        "dispersion_minus_baseline": differences,
        "by_seed": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.asset, allow_pickle=False) as data:
        pools = {lang: data[lang] for lang in ("en", "de")}
    if pools["en"].shape != (40, 12, 4, 384):
        raise ValueError("unexpected ASSET pilot shape")
    result = experiments(pools)
    tested = result["means"]["dispersion"]
    best = max(result["means"][m]["de"]["auroc"] for m in ("semfield", "semfield_pl"))
    result["gate_h4_1"] = (
        tested["en"]["auroc"] >= 0.70
        and tested["de"]["paired_win"] >= 0.65
        and tested["de"]["auroc"] >= best - 0.05
    )
    result["asset_features_sha256"] = {
        lang: hashlib.sha256(x.tobytes()).hexdigest() for lang, x in pools.items()
    }
    # Exact intervals for any observed count in this small pilot.
    result["intervals_by_count"] = [rate(k, 40) for k in range(41)]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("gate_h4_1", result["gate_h4_1"])
    for method, row in result["means"].items():
        print(method, row["en"]["auroc"], row["de"]["auroc"], row["de"]["paired_win"])


if __name__ == "__main__":
    main()
