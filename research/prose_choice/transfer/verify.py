"""Independent finite differences and score-function checks for the local P3b claim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from research.prose_choice.transfer.metric import fit, inner, moment_error, normalize


def soft_plan(logits, eta):
    rows, cols = logits.shape
    p = np.exp(eta * logits)
    for _ in range(1000):
        p /= p.sum(axis=1, keepdims=True)
        p *= (rows / cols) / p.sum(axis=0, keepdims=True)
        if abs(p.sum(axis=1)-1).max() < 1e-14:
            return p
    raise ArithmeticError("Sinkhorn iteration did not converge")


def derivative(logits):
    row_centered = logits - logits.mean(axis=-1, keepdims=True)
    return (row_centered - row_centered.mean(axis=-2, keepdims=True)) / logits.shape[-1]


def verify():
    rng = np.random.default_rng(53364)
    k, b, d, m = 4, 8, 7, 3
    h = 1e-5
    worst = 0.0
    for _ in range(50):
        scores = rng.normal(size=(b, k))
        finite = (soft_plan(scores, h) - soft_plan(scores, -h)) / (2*h)
        worst = max(worst, float(np.max(np.abs(finite - derivative(scores)))))
    if worst >= 1e-7:
        raise ArithmeticError("plan derivative test failed")

    x = normalize(rng.normal(size=(m, k, d)))
    y = normalize(x + .24 * rng.normal(size=x.shape))
    x[1, 0] = x[1, 1]
    y[1, 0] = y[1, 1]
    estimated = []
    for _ in range(50):
        g = rng.normal(size=(1000, m, b, d))
        picked = rng.integers(k, size=(len(g), m))
        pos = np.arange(m)
        z = (g[:, :, 0] * y[pos, picked]).sum(axis=(1, 2)) / np.sqrt(m)
        l = np.einsum("qmbd,mkd->qmbk", g, x)
        score = k * derivative(l)[np.arange(len(g))[:, None], pos, 0, picked].sum(axis=-1)
        estimated.append(np.column_stack([score * (z > norm.isf(a)) for a in (.01, .001)]))
    values = np.concatenate(estimated)
    response = {}
    for a, observations in zip((.01, .001), values.T, strict=True):
        expected = (1-1/b) * norm.pdf(norm.isf(a)) * np.sqrt(m) * inner(x, y)
        se = observations.std(ddof=1) / np.sqrt(len(values))
        error = abs(expected-observations.mean()) / se
        if not np.isfinite(error) or error >= 5:
            raise ArithmeticError("local power diagnostic failed")
        response[str(a)] = {
            "derivative": float(expected), "mc": float(observations.mean()),
            "se": float(se), "abs_z": float(error),
        }
    x = normalize(rng.normal(size=(63, 4, 32)))
    y = normalize(x + .40 * rng.normal(size=x.shape))
    models, _ = fit(x, y, rank=7)
    transfer = models["transfer"]
    report = moment_error(transfer, x, y)
    # Force exactly zero input after mean subtraction and a strong shift elsewhere.
    x[0, 0] = transfer.mean
    y = y * 7
    shifted = moment_error(transfer, x, y)
    return {
        "seed": 53364, "observations": len(values), "max_plan_error": worst,
        "operating_points": response, "normalization": report, "shifted": shifted,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    result = verify()
    parser.parse_args().output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)

