"""H3.1–2. Synthetic distribution checks, not language model experiments."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from wassermark.evaluation import empirical_pvalues

ALPHAS = (0.01, 0.001)


def summary(rates):
    a = np.asarray(rates)
    return {
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "q95": float(np.quantile(a, 0.95)),
        "q99": float(np.quantile(a, 0.99)),
    }


def key_domains():
    """Evaluate every frozen key on the same samples in each domain."""
    rng = np.random.default_rng(314159)
    keys = rng.standard_normal((64, 1024))

    def text_vectors(n, rho, axis=0):
        v = rng.standard_normal((n, 64))
        v[:, axis] = 0
        v *= np.sqrt(1 - rho) / np.linalg.norm(v, axis=1)[:, None]
        v[:, axis] = np.sqrt(rho)
        return v

    results = {}
    for rho in (0.0, 0.5):
        calibration = text_vectors(3999, rho) @ keys
        evaluation = text_vectors(4096, rho) @ keys
        shifted = text_vectors(4096, rho, 1) @ keys if rho else None
        calibration.sort(axis=0)
        for alpha in ALPHAS:
            rank = int(alpha * (len(calibration) + 1))
            threshold = calibration[-rank]
            tests = {
                "analytic": evaluation > norm.isf(alpha),
                "calibrated": evaluation > threshold,
            }
            if shifted is not None:
                tests["calibrated_other_axis"] = shifted > threshold
            results[f"rho={rho},alpha={alpha}"] = {
                k: summary(v.mean(axis=0)) for k, v in tests.items()
            }
    return results


def scan_pilot(denmark_metrics=None):
    rng = np.random.default_rng(271828)
    width = 26
    idx = np.arange(width)
    correlation = 0.85 ** np.abs(idx[:, None] - idx[None, :])
    transform = np.linalg.cholesky(correlation).T

    def null(n):
        return rng.standard_normal((n, width)) @ transform

    rows = []
    original = None
    if denmark_metrics:
        # External trusted checkout specified by caller. Only NumPy is needed.
        spec = importlib.util.spec_from_file_location("denmark_metrics", denmark_metrics)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = module.calibrated_scan_scores
    for _ in range(32):
        calibration = null(10000)
        neg, pos = null(4096), null(4096)
        pos += 4 * correlation[rng.integers(width, size=len(pos))]
        samples = np.vstack([neg, pos])
        channel_p = np.column_stack(
            [empirical_pvalues(calibration[:, j], samples[:, j]) for j in idx]
        )
        naive = channel_p.min(axis=1)
        p = {
            "bonferroni": np.minimum(1, width * naive),
            "max": empirical_pvalues(calibration.max(axis=1), samples.max(axis=1)),
            "single_13": channel_p[:, 12],
            "naive": naive,
        }
        if original is not None:
            np.testing.assert_allclose(
                original(samples, calibration), -np.log(p["bonferroni"]), atol=1e-14
            )
        rows.append({
            f"{name},alpha={alpha}": {
                "fpr": float((values[: len(neg)] <= alpha).mean()),
                "tpr": float((values[len(neg) :] <= alpha).mean()),
            }
            for name, values in p.items()
            for alpha in ALPHAS
        })
    return {
        "rates": {
            name: {
                metric: summary([row[name][metric] for row in rows])
                for metric in ("fpr", "tpr")
            }
            for name in rows[0]
        },
        "replicates": rows,
        "denmark_rows_crosschecked": 32 * 8192 if original else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--denmark-metrics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    shifts = key_domains()
    scan = scan_pilot(args.denmark_metrics)
    gate1 = shifts["rho=0.5,alpha=0.01"]
    rates = scan["rates"]
    gate2 = rates["max,alpha=0.001"]
    gate3 = rates["max,alpha=0.01"]
    output = {
        "synthetic_only": True,
        "gate_h3_1": (
            gate1["analytic"]["q95"] > 0.03 and gate1["calibrated"]["q95"] < 0.02
        ),
        "gate_h3_2": (
            gate2["tpr"]["mean"] >= 0.2
            and gate2["fpr"]["mean"] <= 0.0015
            and gate2["tpr"]["mean"] - rates["single_13,alpha=0.001"]["tpr"]["mean"] >= 0.1
            and gate3["fpr"]["mean"] <= 0.012
            and gate3["tpr"]["mean"] - rates["bonferroni,alpha=0.01"]["tpr"]["mean"] >= -0.02
        ),
        "fixed_keys": shifts,
        "scan": scan,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    del scan["replicates"]
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
