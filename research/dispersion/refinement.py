"""Exploratory H4.3, retaining previous candidates and keys. No new test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import chdtr

from research.dispersion.pilot import (
    SEEDS, choices, confidence_for_auc_difference, gather,
)
from wassermark.dispersion import analytic_pvalue, key_for


def replacement_pvalues(others, row, key):
    """Lower-tail span p for each replacement, using one common decomposition."""
    y = np.asarray(others, dtype=np.float64)
    center = y.mean(axis=0)
    _, s, vt = np.linalg.svd(y - center, full_matrices=False)
    tol = max(y.shape) * np.finfo(np.float64).eps * max(1.0, s[0])
    basis = vt[s > tol]
    z = basis @ key
    q = float(z @ z)
    diff = np.asarray(row, dtype=np.float64) - center
    residual = diff - (diff @ basis.T) @ basis
    length = np.linalg.norm(residual, axis=1)
    active = length > tol
    increment = np.divide(
        residual @ key, length, out=np.zeros(len(row)), where=active
    )
    rank = len(basis) + active.astype(int)
    return np.where(rank == 0, 1.0, chdtr(rank, q + increment**2))


def refine(x, key, initial):
    """Three cyclic coordinate passes, retaining current choices on ties."""
    selected = initial.copy()
    rows = x[np.arange(len(x)), selected].copy()
    positions = np.arange(len(x))
    for _ in range(3):
        before = selected.copy()
        for i, variants in enumerate(x):
            p = replacement_pvalues(rows[positions != i], variants, key)
            candidate = np.argmin(p)
            if p[candidate] < p[selected[i]] - 1e-14:
                selected[i] = candidate
                rows[i] = variants[candidate]
        if np.array_equal(before, selected):
            break
    return selected


def run(x, de):
    kernels = {lang: {"initial": [], "refined": [], "joint": []} for lang in ("en", "de")}
    results = []
    for seed in SEEDS:
        key = key_for(seed, x.shape[-1], x.shape[1], "dispersion")
        initial = choices(x, key, "dispersion")
        joint = choices(x, key, "field_joint")
        improved = np.stack([refine(a, key, ix) for a, ix in zip(x, initial, strict=True)])
        for lang, aligned in (("en", x), ("de", de)):
            previous = None
            for name, ix in (("initial", initial), ("refined", improved), ("joint", joint)):
                method = "field_joint" if name == "joint" else "dispersion"
                pos = np.array([analytic_pvalue(doc, key, method) for doc in gather(aligned, ix)])
                neg = np.array([analytic_pvalue(doc, key, method) for doc in aligned[:, :, 0]])
                pairs = (pos[:, None] < neg).astype(float) + 0.5 * (pos[:, None] == neg)
                kernels[lang][name].append(pairs)
                if name == "initial":
                    previous = pos
                if name == "refined" and lang == "en" and np.any(pos > previous + 1e-10):
                    raise AssertionError("an update worsened the original-language objective")
                results.append({
                    "seed": seed,
                    "language": lang,
                    "method": name,
                    "auroc": float(pairs.mean()),
                    "changed": int(np.count_nonzero(initial != ix)),
                    "slots": initial.size,
                    "tp_at_analytic_1pct": int(np.count_nonzero(pos <= 0.01)),
                    "tp_at_analytic_0.1pct": int(np.count_nonzero(pos <= 0.001)),
                    "fp_at_analytic_1pct": int(np.count_nonzero(neg <= 0.01)),
                    "fp_at_analytic_0.1pct": int(np.count_nonzero(neg <= 0.001)),
                    "n": len(aligned),
                })
    summary = {}
    for lang, groups in kernels.items():
        means = {k: np.mean(v, axis=0) for k, v in groups.items()}
        summary[lang] = {
            "auroc": {k: float(v.mean()) for k, v in means.items()},
            "refined_minus_initial": confidence_for_auc_difference(means["refined"], means["initial"]),
            "refined_minus_joint": confidence_for_auc_difference(means["refined"], means["joint"]),
        }
    de_auc = summary["de"]["auroc"]
    return {
        "reuses_pilot": True,
        "gate_h4_3": (
            de_auc["refined"] >= de_auc["initial"] + 0.03
            and de_auc["refined"] >= de_auc["joint"] - 0.03
        ),
        "summary": summary,
        "by_seed": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.asset, allow_pickle=False) as data:
        result = run(data["en"], data["de"])
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["gate_h4_3"], result["summary"])
