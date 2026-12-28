"""H10 synthetic conditional-variance and permutation resolution checks."""

from __future__ import annotations

import argparse
import json
from math import factorial, prod
from pathlib import Path

import numpy as np
from scipy.stats import binom

from wassermark.fractional import position_map

DRAWS = 9999
SIZES = (6, 9, 12)


def check_moment(m):
    l = position_map(m, 6)
    c = l - l.mean(axis=0)
    gram = c.T @ c
    tr = np.trace(gram)
    rank = tr**2 / np.sum(gram * gram)
    variance = 2 / ((m - 1) * rank)
    x = np.random.default_rng([665501, m]).standard_normal((20000, m, 6))
    cost = c @ np.swapaxes(x - x.mean(axis=1, keepdims=True), 1, 2)
    v = np.sum(cost * cost, axis=(1, 2)) / ((m - 1) * tr)
    sem = v.std(ddof=1) / np.sqrt(len(v))
    sev = ((v - 1.)**2).std(ddof=1) / np.sqrt(len(v))
    if abs(v.mean() - 1.) > 5 * sem or abs(np.mean((v - 1.)**2) - variance) > 5 * sev:
        raise ArithmeticError("conditional variance moments out of range")
    return {
        "m": m, "effective_rank": float(rank), "count": len(v),
        "mean": float(v.mean()), "se_mean": float(sem),
        "predicted_variance": float(variance), "observed_mse": float(np.mean((v - 1.)**2)),
        "se_mse": float(sev), "quantile_v": {
            str(q): float(np.quantile(v, q)) for q in (0.05, 0.5, 0.95)
        },
    }


def resolution(m, shape):
    basis = position_map(m, 6, shape)
    _, counts = np.unique(basis, axis=0, return_counts=True)
    words = factorial(m) // prod(factorial(int(k)) for k in counts)
    p = 1.0 / words
    scores = {}
    for rate in (100, 1000):
        cutoff = (DRAWS + 1) // rate
        exact_level = (words // rate) / words
        realized = None
        # A controlled idealization: no ties apart from equal slot rows.
        # The right Riemann sum differs from the level by at most 1/words.
        if words <= 400000:
            realized = float(binom.cdf(
                cutoff - 1, DRAWS, np.arange(1, words + 1) / words
            ).mean())
        scores[str(1 / rate)] = {
            "perfect_order_full_reject": p <= 1 / rate,
            "perfect_order_mc_power": float(binom.cdf(cutoff - 1, DRAWS, p)),
            "full_null_size": exact_level,
            "mc_null_size": realized,
            "mc_null_interval": [max(0.0, 1 / rate - p), 1 / rate],
        }
    return {"m": m, "shape": shape, "distinct_words": words, "p_min": p, "levels": scores}


def main():
    return {
        "draws": DRAWS,
        "moments": [check_moment(m) for m in SIZES],
        "resolution": [resolution(m, s) for m in range(2, 17) for s in ("linear", "step")],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(main(), indent=2, allow_nan=False) + "\n")
