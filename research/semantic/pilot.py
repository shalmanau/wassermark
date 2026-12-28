"""Pre-registered H1a and H1b pilot. Run after prepare.py pilot and unit tests."""

import argparse
import json
from pathlib import Path

import numpy as np

from wassermark.semantic import (
    detect_order,
    inversion_pvalue,
    order_key,
    watermark_order,
)


def gradient():
    rng = np.random.default_rng(2027)
    n, d, draws = 10, 64, 20_000
    x = rng.normal(0.0, 0.005, size=(n, d))
    x[:, 0] = 1
    x[:, 1] = np.linspace(-1, 1, n)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = x - x.mean(axis=0)
    u, _, vt = np.linalg.svd(y, full_matrices=False)
    b = u[:, :n - 1] @ vt[:n - 1]
    error = float(np.max(np.abs(b @ b.T - (np.eye(n) - 1 / n))))
    keys = rng.standard_normal((d, draws))
    left, right = np.triu_indices(n, k=1)
    cdf = np.array([inversion_pvalue(n, k) for k in range(len(left) + 1)])
    output = {"n": n, "draws": draws, "gram_error": error}
    passed = error < 1e-8
    for name, matrix in [("raw", y), ("whiten", b)]:
        scores = matrix @ keys
        ds = (scores[left] > scores[right]).sum(axis=0)
        output[name] = {}
        for alpha in (0.01, 0.001):
            expected = float(cdf[cdf <= alpha].max())
            k = int((cdf[ds] <= alpha).sum())
            deviation = (k / draws - expected) / np.sqrt(expected * (1 - expected) / draws)
            output[name][alpha] = {
                "count": k, "observed": k / draws,
                "discrete_level": expected, "standard_errors": float(deviation),
            }
            if name == "whiten":
                passed = passed and bool(abs(deviation) < 5)
    output["passed"] = passed
    return output


def pilot(root):
    n = 12
    rows = json.loads((root / "manifest.json").read_text())["n"]
    data = {
        field: np.load(root / f"{field}.npy")[:rows // n * n].reshape(-1, n, 384)
        for field in ("en", "de", "fr", "alt")
    }
    count = len(data["en"])
    rng = np.random.default_rng(317)
    shuffles = np.array([rng.permutation(n) for _ in range(count)])
    out = {"lists": count, "items_per_list": n, "unused_rows": rows % n, "results": []}
    for seed in [2027, 2039, 2053]:
        key = order_key(seed, 384)
        for white in [True, False]:
            orders = [watermark_order(x, key, whiten=white) for x in data["en"]]
            exact = all(np.array_equal(np.sort(ix), np.arange(n)) for ix in orders)
            result = {"seed": seed, "whiten": white, "preserved": exact}
            for field, groups in list(data.items()) + [("shuffle", data["en"])]:
                marked = []
                unmarked = []
                for x, ix, shuffle in zip(groups, orders, shuffles, strict=True):
                    if field == "shuffle":
                        marked.append(detect_order(x[ix[shuffle]], key, whiten=white).pvalue)
                        unmarked.append(detect_order(x[shuffle], key, whiten=white).pvalue)
                    else:
                        marked.append(detect_order(x[ix], key, whiten=white).pvalue)
                        unmarked.append(detect_order(x, key, whiten=white).pvalue)
                result[field] = {
                    alpha: {
                        "tp": int((np.array(marked) <= alpha).sum()),
                        "fp": int((np.array(unmarked) <= alpha).sum()),
                    } for alpha in [0.01, 0.001]
                }
            out["results"].append(result)
    primary = out["results"][0]
    out["passed"] = bool(
        primary["de"][0.01]["tp"] >= 0.4 * count
        and primary["shuffle"][0.01]["tp"] <= 0.1 * count
        and primary["preserved"]
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a = gradient()
    output = {"gradient": a}
    if a["passed"]:
        output["pilot"] = pilot(args.cache / "pilot")
    args.output.write_text(json.dumps(output, indent=2) + "\n")
