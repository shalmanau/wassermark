"""Secondary H4.4 screening on the same 40 development lists."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.dispersion.trend import direction, expected_inversions
from research.dispersion.trend_eval import CONDITIONS, SEEDS, edits, evaluate
from wassermark.semantic import inversion_pvalue


def check_noise():
    rng = np.random.default_rng(451)
    z = np.linspace(-1.5, 1.5, 12)
    noisy = z + 0.5 * rng.standard_normal((50000, len(z)))
    count = np.zeros(len(noisy))
    for j in range(1, len(z)):
        count += (noisy[:, :j] > noisy[:, j, None]).sum(axis=1)
    expectation = expected_inversions(z)
    max_d = max(d for d in range(67) if inversion_pvalue(12, d) <= 0.01)
    return {
        "expected": expectation,
        "simulated": float(count.mean()),
        "absolute_error": abs(expectation - float(count.mean())),
        "max_accepted_inversions_at_1pct": max_d,
        "probability_missed": float(np.mean(count > max_d)),
        "markov_upper_bound": min(1.0, expectation / (max_d + 1)),
    }


def run(original, de):
    if original.shape != (40, 12, 4, 384) or original.shape != de.shape:
        raise ValueError("this script uses only the 40 ASSET pilot lists")
    check = check_noise()
    if check["absolute_error"] > 0.1:
        raise AssertionError("Gaussian-noise formula mismatched")
    keep, shuffle = edits(len(original))
    results = []
    for seed in SEEDS:
        key = direction(seed, 12, 384, "gaps")
        pos, neg, abstain, _ = evaluate(original, de, key, "gaps", keep, shuffle)
        results.append({
            "seed": seed,
            "n": len(original),
            "abstentions": int(abstain.sum()),
            "conditions": {
                name: {
                    "tp": int((pos[:, j] <= 0.01).sum()),
                    "fp": int((neg[:, j] <= 0.01).sum()),
                }
                for j, name in enumerate(CONDITIONS)
            },
        })
    tpr = float(np.mean([r["conditions"]["de_drop"]["tp"] / r["n"] for r in results]))
    return {"noise": check, "de_drop_tpr": tpr, "passed": tpr >= 0.7, "by_seed": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.asset, allow_pickle=False) as data:
        result = run(data["en"], data["de"])
    print(result)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
