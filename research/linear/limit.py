"""Numerical illustration of LIMIT.md. Gaussian tables only, no text data."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linear_sum_assignment
from scipy.special import log_ndtr, ndtr, ndtri

from wassermark.linear import power_upper
from wassermark.smooth import smooth_root

SIZES = (8, 12, 16, 32, 64, 128)


@lru_cache(maxsize=256)
def gaussian_maximum(k):
    """Expected maximum of k independent standard Gaussian draws."""
    if k == 1:
        return 0.0

    def integrand(t):
        return -math.expm1(k * log_ndtr(t)) - math.exp(k * log_ndtr(-t))

    value, error = quad(integrand, 0.0, np.inf, epsabs=1e-12, epsrel=1e-11)
    if error > 1e-9:
        raise ArithmeticError("uncertain Gaussian maximum")
    return value


def mean_lower(n, profile):
    """Each remaining set of k slots contains this many independent columns."""
    stride = {"iid": 1, "ma1": 2}[profile]
    variance = n if profile == "iid" else n - 1
    expected = math.fsum(gaussian_maximum(math.ceil(k / stride)) for k in range(1, n + 1))
    return expected / math.sqrt((1 - 1 / n) * variance)


def lower(guaranteed_mean, alpha, rho):
    threshold = -ndtri(alpha)
    displacement = rho * guaranteed_mean - threshold
    h2 = max(0.0, displacement) ** 2
    guarantee = max(alpha, h2 / (1 + h2))
    if rho < 1:
        s2 = 1 - rho**2
        phi1 = math.exp(-0.5) / math.sqrt(2 * math.pi)
        guarantee = max(guarantee, ndtr(displacement / math.sqrt(s2)) - rho**2 * phi1 / (2 * s2))
    return float(guarantee)


def diagonal_scores(n, profile):
    samples = 4000 if n <= 64 else 1000
    root = smooth_root(n, profile)
    variance = n if profile == "iid" else n - 1
    rng = np.random.default_rng([719028, n])
    out = []
    block = min(512, 1_000_000 // (n * n))
    for start in range(0, samples, block):
        size = min(block, samples - start)
        u = rng.standard_normal((size, n, n))
        if profile == "ma1":
            u = u @ root
        z = (u - u.mean(axis=1, keepdims=True)) / math.sqrt((1 - 1 / n) * variance)
        for table in z:
            row, col = linear_sum_assignment(table, maximize=True)
            out.append(table[row, col].sum())
    return np.asarray(out)


def illustrate(n, profile):
    scores = diagonal_scores(n, profile)
    b = math.sqrt(2 * math.lgamma(n + 1))
    g = mean_lower(n, profile)
    report = {
        "n": n, "profile": profile, "samples": len(scores),
        "mean_lower": g, "mean_upper": b,
        "observed_mean": float(scores.mean()), "observed_variance": float(scores.var(ddof=1)),
        "mean_se": float(scores.std(ddof=1) / math.sqrt(len(scores))), "power": [],
    }
    assert g - 5 * report["mean_se"] <= scores.mean() <= b + 5 * report["mean_se"]
    for alpha in (0.01, 0.001):
        t = -ndtri(alpha)
        for label, rho in (("critical", t / b), ("half", 0.5), ("full", 1.0)):
            probability = (
                ndtr((rho * scores - t) / math.sqrt(1 - rho**2))
                if rho < 1 else (scores > t).astype(float)
            )
            mean = float(probability.mean())
            se = float(probability.std(ddof=1) / math.sqrt(len(scores)))
            lo, hi = lower(g, alpha, rho), power_upper(n, alpha, rho)
            assert lo <= hi + 1e-10
            assert lo - 5 * se - 1e-10 <= mean <= hi + 5 * se + 1e-10
            report["power"].append({
                "alpha": alpha, "condition": label, "transfer": float(rho),
                "lower": lo, "upper": hi, "observed": mean, "se": se,
            })
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for size in SIZES:
        for kind in ("iid", "ma1"):
            record = illustrate(size, kind)
            print(size, kind, record["power"][0], flush=True)
            records.append(record)
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
