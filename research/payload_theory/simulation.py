"""Numerical checks for S2. True scores are shared by all competitors.

The optional S1 input contains scalar projections from Multi30K validation.
It has no text, embeddings, keys or predictions from a held-out experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, linear_sum_assignment
from scipy.special import ndtr, ndtri

from wassermark.evaluation import paired_delta
from wassermark.fractional import position_map

HERE = Path(__file__).parent
MESSAGES = (2, 4, 16, 17)
ALPHAS = (1.0, 0.01, 0.001)
STRENGTHS = (0.0, 2.0, 4.0, 6.0)
LENGTHS = (12, 48, 192)
LABELS = (
    "en", "de", "fr", "alt", "delete", "de_delete", "shuffle", "adj", "de_adj",
    "en_keep8", "de_keep8", "en_keep6", "de_keep6",
)


def codes(m):
    return ("simplex", "independent", "paired") if m % 2 == 0 else ("simplex", "independent")


def phi(x):
    return np.exp(-0.5 * np.square(x)) / np.sqrt(2 * np.pi)


def half_normal(x):
    return np.maximum(0.0, 2.0 * ndtr(x) - 1.0)


class Grid:
    """CDF of a regular simplex maximum. Tabulate increasing dictionary sizes."""

    def __init__(self, step=0.0005):
        self.step = step
        self.x = np.linspace(0.0, 12.0, round(12.0 / step) + 1)
        self.mass_error = {}
        self.cdfs = {}
        for m in range(3, max(MESSAGES) + 1):
            density = m * phi(self.x) * self.indicator(self.x, m, "simplex")
            cdf = cumulative_simpson(density, x=self.x, initial=0.0)
            self.mass_error[m] = abs(float(cdf[-1]) - 1.0)
            if self.mass_error[m] > 1e-8:
                raise ArithmeticError("simplex density does not integrate to one")
            cdf = np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))
            cdf[-1] = 1.0
            self.cdfs[m] = PchipInterpolator(self.x, cdf, extrapolate=False)

    def cdf(self, x, m):
        if m == 2:
            return half_normal(x)
        return self.cdfs[m](np.clip(x, 0.0, 12.0))

    def threshold(self, m, alpha, code):
        if code not in codes(m):
            raise ValueError("unavailable code")
        if alpha == 1.0:
            return -np.inf if code == "independent" else 0.0
        if code == "independent":
            return float(ndtri((1.0 - alpha) ** (1 / m)))
        if code == "paired":
            return float(ndtri((1.0 + (1.0 - alpha) ** (2 / m)) / 2))
        return float(brentq(lambda x: self.cdf(x, m) - (1 - alpha), 0.0, 12.0))

    def indicator(self, z, m, code):
        """Probability that the transmitted projection z beats every rival."""
        z = np.asarray(z)
        if code == "independent":
            return ndtr(z) ** (m - 1)
        if code == "paired" or m == 2:
            return (z > 0) * (half_normal(z) ** (m // 2 - 1))
        if code != "simplex":
            raise ValueError("unknown code")
        return self.cdf(z * np.sqrt(m / (m - 2)), m - 1)

    def conditional(self, z, m, alpha, code):
        """Return P(correct and accepted), P(any accepted), given z."""
        z = np.asarray(z)
        t = self.threshold(m, alpha, code)
        joint = self.indicator(z, m, code) * (z > t)
        if alpha == 1:
            return joint, np.ones_like(z, dtype=float)
        if code == "independent":
            miss = (z <= t) * (ndtr(t) ** (m - 1))
        elif code == "paired" or m == 2:
            miss = (np.abs(z) <= t) * (half_normal(t) ** (m // 2 - 1))
        else:
            bound = ((m - 1) * t + z) / np.sqrt(m * (m - 2))
            miss = (z <= t) * self.cdf(bound, m - 1)
        return joint, 1.0 - miss

    def integral(self, m, c, alpha, code):
        """Integrate over the true projection, which follows N(c,1)."""
        t = self.threshold(m, alpha, code)
        low, high = max(t, -12.0), 12.0 + c
        steps = int(np.ceil((high - low) / (2 * self.step))) * 2
        x = np.linspace(low, high, steps + 1)
        win = self.indicator(x, m, code)
        if m == 2 and code != "independent":
            # Use the right-hand limit at the endpoint of the integral.
            win[0] = 1.0
        return float(simpson(phi(x - c) * win, x=x))


def numeric_check(grid):
    other = Grid(step=0.001)
    differences = []
    rows = []
    for m in MESSAGES:
        for code in codes(m):
            for alpha in ALPHAS:
                t = grid.threshold(m, alpha, code)
                if np.isfinite(t):
                    differences.append(abs(t - other.threshold(m, alpha, code)))
                for c in STRENGTHS:
                    p = grid.integral(m, c, alpha, code)
                    differences.append(abs(p - other.integral(m, c, alpha, code)))
                    if c == 0:
                        differences.append(abs(p - alpha / m))
                    if m == 2 and code != "independent":
                        differences.append(abs(p - ndtr(c + ndtri(alpha / 2))))
                    rows.append({
                        "m": m, "code": code, "alpha": alpha, "c": c, "joint": p,
                        "threshold": t if np.isfinite(t) else None,
                    })
    if max(differences) > 1e-6:
        raise ArithmeticError("grid discrepancy")
    return {
        "step": grid.step, "max_error": float(max(differences)),
        "mass_error": grid.mass_error, "limits": rows,
    }


def check_rate(observations, target):
    value = float(np.mean(observations))
    target = float(target)
    count = len(observations)
    se = float(np.sqrt(max(0.0, target * (1.0 - target) / count)))
    if abs(value - target) > max(6 * se, 3 / count):
        raise ArithmeticError(f"sampling discrepancy {value=} {target=} {se=}")
    return {"observed": value, "predicted": target, "se": se, "n": count}


def simplex_scores(noise):
    m = noise.shape[1]
    return (noise - noise.mean(axis=1, keepdims=True)) * np.sqrt(m / (m - 1))


def simulate_check(grid):
    records = []
    for m in MESSAGES:
        rng = np.random.default_rng([776601, m])
        values = simplex_scores(rng.standard_normal((100_000, m)))
        for alpha in ALPHAS:
            t = grid.threshold(m, alpha, "simplex")
            for c in STRENGTHS:
                truth = values[:, 0] + c
                rival = values[:, 1:].max(axis=1) - c / (m - 1)
                joint = (truth > t) & (truth > rival)
                target = grid.integral(m, c, alpha, "simplex")
                row = {"m": m, "alpha": alpha, "c": c, "joint": check_rate(joint, target)}
                if c == 0 and alpha < 1:
                    row["fpr"] = check_rate(np.maximum(truth, rival) > t, alpha)
                records.append(row)
        rng = np.random.default_rng([776602, m])
        noise = rng.standard_normal((50_000, m - 1))
        for z in (-2.0, 0.5, 2.0, 4.0):
            # Orthogonal projection onto the sum-zero space of all competitors.
            residual = noise - noise.mean(axis=1, keepdims=True)
            rivals = -z / (m - 1) + np.sqrt(m / (m - 1)) * residual
            rival = rivals.max(axis=1)
            for alpha in ALPHAS:
                t = grid.threshold(m, alpha, "simplex")
                joint, detect = grid.conditional(z, m, alpha, "simplex")
                records.append({
                    "m": m, "alpha": alpha, "z": z,
                    "joint": check_rate((z > t) & (z > rival), joint),
                    "detect": check_rate(np.maximum(z, rival) > t, detect),
                })
    return records


def channel(n, samples=1000):
    """H11, n=l, m=3n/4. Only the true scalar direction affects assignment."""
    m = n * 3 // 4
    k = max(6, int(np.ceil(2 * n / (np.sqrt(1 + n / 2) * np.log(n)))))
    basis = position_map(n, k)
    centered = basis - basis.mean(axis=0)
    centered /= np.linalg.norm(centered)
    row_power = np.sum(centered**2, axis=1)
    scale = m / np.sqrt(n) * np.sqrt(2 * np.log(n / np.sqrt(1 + n / 2)))
    rng = np.random.default_rng([776603, n])
    amplitudes, weights = np.empty(samples), np.empty(samples)
    for i in range(samples):
        x = rng.standard_normal((n, k))
        row, col = linear_sum_assignment(x @ basis.T, maximize=True)
        assignment = row[col.argsort()]
        src = np.sort(rng.choice(n, m, replace=False))
        dst = np.sort(rng.choice(n, m, replace=False))
        amplitudes[i] = np.sum(x[assignment[src]] * centered[dst])
        weights[i] = row_power[dst].sum()
    return k, scale, amplitudes, weights, rng.standard_normal(samples)


def lengths(grid):
    rows = []
    for n in LENGTHS:
        k, scale, gain, power, noise = channel(n)
        for c in STRENGTHS:
            rho = c / scale
            if rho > 1:
                continue
            z = rho * gain + np.sqrt(1.0 - rho**2 * power) * noise
            for alpha in ALPHAS:
                for code in codes(16):
                    joint, detect = grid.conditional(z, 16, alpha, code)
                    p = grid.integral(16, c, alpha, code)
                    rows.append({
                        "n": n, "l": n, "m_retained": 3 * n // 4, "k": k, "samples": len(z),
                        "scale": float(scale), "c": c, "rho": float(rho), "alpha": alpha,
                        "code": code, "mean_shift": float(rho * gain.mean()),
                        "joint": float(joint.mean()), "detect": float(detect.mean()),
                        "joint_se": float(joint.std(ddof=1) / np.sqrt(len(z))),
                        "limit": p, "difference": float(joint.mean() - p),
                    })
    return rows


def observed(values, grid, m, alpha, code):
    z0, z1 = values[..., 0], values[..., 1]
    ok0, ok1 = np.isfinite(z0), np.isfinite(z1)
    score = np.where(ok1, z1, 0.0)
    win = grid.indicator(score, m, code) * ok1
    joint, detection = grid.conditional(score, m, alpha, code)
    joint, detection = joint * ok1, detection * ok1
    fpr = grid.conditional(np.where(ok0, z0, 0.0), m, alpha, code)[1] * ok0
    return {
        "correct": win, "joint": joint, "detected": detection, "fpr": fpr,
        "abstain_null": ~ok0, "abstain_marked": ~ok1,
    }


def real(path, grid):
    rows = []
    retained = {}
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as data:
        for label in LABELS:
            values = np.asarray(data["smooth_" + label], dtype=float)
            if values.shape != (3, 84, 64, 2):
                raise ValueError("wrong S1 score shape")
            digest.update(np.asarray(values, dtype="<f8").tobytes())
            for m in MESSAGES:
                for alpha in ALPHAS:
                    for code in codes(m):
                        summary = observed(values, grid, m, alpha, code)
                        means = {k: float(v.mean()) for k, v in summary.items()}
                        wrong = 1 - means["joint"] / means["detected"] if means["detected"] else None
                        rows.append({
                            "label": label, "m": m, "code": code, "alpha": alpha,
                            "wrong_given_accepted": wrong, **means,
                        })
                        if label == "de_delete" and m == 16 and alpha == 0.01:
                            retained[code] = {
                                k: v.mean(axis=(0, 2)) for k, v in summary.items()
                            }
    a, b = retained["simplex"], retained["independent"]
    test = paired_delta(a["joint"], b["joint"], np.arange(84), seed=38115)
    fpr_delta = float((a["fpr"] - b["fpr"]).mean())
    passed = test["delta"] >= 0.02 and test["lo"] > 0 and abs(fpr_delta) <= 0.005
    return {
        "sha256_true_and_null": digest.hexdigest(), "groups": 84,
        "primary": {"difference": test, "fpr_delta": fpr_delta, "passes": bool(passed)},
        "records": rows,
    }


def save(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--s1", type=Path, help="frozen true.npz file generated by S1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = Grid()
    numeric = numeric_check(table)
    synthetic = simulate_check(table)
    save(args.out / "validation.json", {"numerical": numeric, "direct": synthetic})
    print("validated", numeric["max_error"], flush=True)
    save(args.out / "finite.json", lengths(table))
    if args.s1 is not None:
        result = real(args.s1, table)
        save(args.out / "s1.json", result)
        print(result["primary"])
