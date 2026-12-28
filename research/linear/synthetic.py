"""Verify the frozen H5e null, expected scores, and Gaussian channel bound."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr

from wassermark.linear import (
    DRAW_COUNT, estimate_moment, matched_samples, power_upper, score, slot_probabilities,
    weights, weights_from_moment,
)
from wassermark.smooth import smooth_covariance, smooth_root

CHECK_SEED = 719024
ALPHAS = (0.01, 0.001)
RHO = (0, 0.25, 0.5, 0.75, 1)


def inner(a, b, c):
    return float(np.sum((a @ c) * b))


def fit_checks():
    results = []
    for n in (12, 8, 16):
        begin = perf_counter()
        fit = estimate_moment(n, "ma1")
        elapsed = perf_counter() - begin
        external = estimate_moment(n, "ma1", seed=CHECK_SEED)
        c = smooth_covariance(n, "ma1")
        for m in (n - n // 4, n):
            w, v = [weights_from_moment(m, "ma1", d) for d in (fit, external)]
            np.testing.assert_allclose(w, weights(m, n, "ma1"))
            cosine = inner(w, v, c) / math.sqrt(inner(w, w, c) * inner(v, v, c))
            variance = inner(w, w, c) / (1 - 1 / m)
            assert abs(variance - 1) < 1e-9 and cosine >= 0.99
            results.append({
                "m": m, "n": n, "weight_cosine_in_C": cosine,
                "null_variance": variance, "fit_wall_s_per_n": elapsed,
            })
    return results


def synthetic_input(profile):
    """Direct embedding with original IDs, before any deletion or sorting."""
    n, m = 12, 9
    c = smooth_root(n, profile)
    original = (np.eye(n) - 1 / n) / math.sqrt(1 - 1 / n)
    retained = (np.eye(m, n) - np.eye(m, n).mean(axis=0)) / math.sqrt(1 - 1 / m)
    r = float((original[:m] * retained).sum() / n)
    rng0 = np.random.default_rng([719025, n])
    rng1 = np.random.default_rng([719026, n])
    linear, diagonal, null = [], [], []
    div = math.sqrt(m - (profile == "ma1"))
    for start in range(0, 60000, 500):
        z = rng0.standard_normal((500, m, n)) @ c
        null.append(score((z - z.mean(axis=1, keepdims=True)) / math.sqrt(1 - 1 / m), profile))
        if start >= 20000:
            continue
        key = rng1.standard_normal((500, n, n)) @ c
        full = original @ key
        compact_order = []
        for matrix in full:
            rows, cols = linear_sum_assignment(matrix, maximize=True)
            assert np.array_equal(rows, np.arange(n))
            compact_order.append(cols[:m].argsort())
        observed = (retained @ key)[np.arange(500)[:, None], np.stack(compact_order)]
        linear.append(score(observed, profile))
        diagonal.append(np.trace(observed, axis1=1, axis2=2) / div)
    return r, np.concatenate(null), np.stack([np.concatenate(linear), np.concatenate(diagonal)])


def predicted(profile, r):
    """Independent Monte Carlo for each projected mean, with standard errors."""
    m, n = 9, 12
    p = slot_probabilities(m, n)
    v = np.stack([
        weights(m, n, profile), np.eye(m, n) / math.sqrt(m - (profile == "ma1")),
    ])
    v -= v.mean(axis=1, keepdims=True)
    values = []
    for samples in matched_samples(n, profile, seed=CHECK_SEED):
        if profile == "iid":
            # D = F_I H_n/(n-1). Only F_I is estimated in the iid case.
            f = np.trace(samples, axis1=1, axis2=2)
            slopes = np.einsum("ij,kij->k", p, v) * r / (m - 1)
            assert abs(slopes[1] - r * m / (n * (n - m + 1)) / math.sqrt(m)) < 1e-12
            values.append(slopes[:, None] * f[None, :])
        else:
            sym = 0.5 * (samples + samples[:, ::-1, ::-1])
            coefficient = (p.T @ v) * ((n - 1) * r / (m - 1))
            values.append(np.einsum("kij,bij->kb", coefficient, sym))
    return np.concatenate(values, axis=1)


def profile_check(profile):
    r, null, observed = synthetic_input(profile)
    prediction = predicted(profile, r)
    result = {"r": r, "null": {}, "mean_test": {}, "caps": {}}
    for alpha in ALPHAS:
        k = int((ndtr(-null) <= alpha).sum())
        z = (k - len(null) * alpha) / math.sqrt(len(null) * alpha * (1 - alpha))
        assert abs(z) < 5
        result["null"][str(alpha)] = {"positives": k, "n": len(null), "z": z}
    for label, obs, ref in zip(("linear", "diagonal"), observed, prediction, strict=True):
        a = float(obs.mean())
        b = float(ref.mean())
        se = math.sqrt(obs.var(ddof=1) / len(obs) + ref.var(ddof=1) / len(ref))
        assert abs(a - b) < 5 * se
        result["mean_test"][label] = {
            "observed": a, "predicted": b, "standard_error": se,
            "n": len(obs), "reference_draws": len(ref), "z": (a - b) / se,
        }
    for alpha in ALPHAS:
        rows = []
        for rho in RHO:
            x = observed[0]
            mixed = rho * x + math.sqrt(1 - rho**2) * null[:len(x)]
            tpr = float((ndtr(-mixed) <= alpha).mean())
            upper = power_upper(9, alpha, rho)
            assert tpr <= upper + 5 * math.sqrt(upper * (1 - upper) / len(x))
            rows.append({"lambda": rho, "upper": upper, "observed": tpr, "n": len(x)})
        result["caps"][str(alpha)] = rows
    return result


def run():
    fit = fit_checks()
    checks = {profile: profile_check(profile) for profile in ("iid", "ma1")}
    return {"draw_count": DRAW_COUNT, "precomputation": fit, "profiles": checks, "passed": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = run()
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for name, result in output["profiles"].items():
        print(name, result["mean_test"], result["null"])
