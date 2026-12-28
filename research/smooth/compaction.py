"""Numerical check of H5d after deleting fixed source IDs and closing gaps."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

from pilot import edits
from transfer import PROFILES, matched, optimal
from wassermark.assignment import transform
from wassermark.smooth import smooth_root


LENGTHS = (2, 4, 8, 12, 16)
REF_DRAWS, SYNTH_DRAWS, REAL_DRAWS = 20_000, 10_000, 128


def profiles(n):
    return {"identity": np.arange(n), "adjacent": np.arange(n) ^ 1}


def probabilities(n, m, q):
    """p[j,t] is the chance that slot j survives and has compact index t."""
    def binom(a, k):
        return comb(a, k) if 0 <= k <= a else 0
    return np.array([
        [binom(j, r) * binom(n-j-1, m-r-1) / comb(n, m) for r in range(m)]
        for j in q
    ])


def check_combinatorics():
    comparisons = 0
    for n in LENGTHS:
        h = np.eye(n) - 1 / n
        for m in range(2, n + 1):
            for name, q in profiles(n).items():
                p = probabilities(n, m, q)
                assert np.max(np.abs(p.sum(0) - 1)) < 1e-10
                assert np.max(np.abs(p.sum(1) - m / n)) < 1e-10
                if n <= 8:
                    counts = np.zeros_like(p)
                    for subset in combinations(range(n), m):
                        order = sorted(subset, key=q.__getitem__)
                        counts[order, np.arange(m)] += 1
                    assert np.max(np.abs(p - counts / comb(n, m))) < 1e-10
                if name == "identity":
                    explicit = (h[:, :m] * p).sum() / (m - 1)
                    assert abs(explicit - m / (n * (n - m + 1))) < 1e-10
                comparisons += 1
    return comparisons


def simplex(n):
    return (np.eye(n) - 1/n) / np.sqrt(1 - 1/n)


def estimates(n, rows):
    """Estimate F_I and the center-corrected coefficient from independent rows."""
    clean = np.trace(rows, axis1=1, axis2=2)
    result = {}
    for m in range(2, n+1):
        for name, q in profiles(n).items():
            p = probabilities(n, m, q)
            value = (n-1)/(m-1) * np.einsum("bij,ij->b", rows[:, :, :m], p)
            ratio = value.mean() / clean.mean()
            result[(m, name)] = {
                "coefficient": float(value.mean()),
                "se": float(value.std(ddof=1) / np.sqrt(len(value))),
                "relative_to_correct": float(ratio),
                "se_relative": float(
                    np.std(value - ratio * clean, ddof=1) / (np.sqrt(len(clean)) * clean.mean())
                ),
            }
    return result


def direct(assignment, scores, q):
    """Compact surviving assigned positions and sum the observed leading diagonal."""
    # assignment already has only the m surviving rows, in source-ID order.
    order = np.argsort(q[assignment], axis=1)
    reordered = np.take_along_axis(scores, order[..., None], axis=1)
    return np.trace(reordered, axis1=1, axis2=2)


def comparison(ref, r, observed):
    """observed shape (lists, independent keyed trials per fixed list)."""
    prediction = r * ref["coefficient"]
    obs = float(observed.mean())
    variance = observed.var(axis=1, ddof=1).sum() / (observed.shape[1] * len(observed)**2)
    stderr = float(np.sqrt(variance + (r * ref["se"])**2))
    return {
        "r": float(r), "predicted": float(prediction), "observed": obs,
        "se_diff": stderr, "z": float((obs - prediction) / stderr),
    }


def synthetic(n):
    ref_rng = np.random.default_rng([89121, n])
    obs_rng = np.random.default_rng([89122, n])
    z = ref_rng.standard_normal((REF_DRAWS, n, n))
    g = obs_rng.standard_normal((SYNTH_DRAWS, n, n))
    b = simplex(n)
    out, lookup = [], {}
    for profile in PROFILES:
        root = smooth_root(n, profile)
        ref_scores = (z - z.mean(axis=1, keepdims=True)) @ root / np.sqrt(1 - 1/n)
        rows = matched(ref_scores, optimal(ref_scores))
        ref = estimates(n, rows)
        lookup[profile] = ref
        key = g @ root
        assigned = optimal(b @ key)
        for m in range(2, n + 1):
            other = np.zeros((m, n))
            other[:, :m] = simplex(m)
            r = (b[:m] * other).sum() / n
            assert np.isclose(r, m/n * np.sqrt((1 - 1/m) / (1 - 1/n)))
            scores = other @ key
            for name, q in profiles(n).items():
                observed = direct(assigned[:, :m], scores, q)
                coeff = ref[(m, name)]
                row = {
                    "n": n, "m": m, "profile": profile, "q": name, **coeff,
                    **comparison(coeff, r, observed[None, :]),
                }
                if profile == "iid" and name == "identity":
                    truth = m / (n * (n - m + 1))
                    ratio_se = coeff["se_relative"]
                    delta = coeff["relative_to_correct"] - truth
                    row["exact_ratio"] = truth
                    row["z_ratio"] = float(delta / ratio_se) if ratio_se > 1e-12 else 0.0
                    if ratio_se <= 1e-12:
                        assert abs(delta) < 1e-10
                out.append(row)
    return out, lookup


def real(cache, reference):
    rng = np.random.default_rng(89123)
    n = 12
    data = {
        label: np.load(cache / (label + ".npy"))[:84 * n].reshape(84, n, -1)
        for label in ("en", "de")
    }
    observed, r, records = {}, {}, []
    for i, mask in enumerate(edits()[0]):
        drivers = rng.standard_normal((REAL_DRAWS, data["en"].shape[-1], n))
        b = transform(data["en"][i])
        assert b is not None
        for profile in PROFILES:
            key = drivers @ smooth_root(n, profile)
            assignment = optimal(b @ key)
            for m in (12, 11, 9):
                keep = np.ones(n, dtype=bool)
                keep[mask[:n-m]] = False
                for field, texts in data.items():
                    other = transform(texts[i, keep])
                    assert other is not None
                    assert np.linalg.norm(other.sum(axis=0)) < 1e-10
                    scores = other @ key
                    overlap = (b[keep] * other).sum() / n
                    for name, q in profiles(n).items():
                        label = (profile, m, field, name)
                        observed.setdefault(label, []).append(direct(assignment[:, keep], scores, q))
                        r.setdefault(label, []).append(overlap)
    for (profile, m, field, name), obs in observed.items():
        avg = np.mean(r[(profile, m, field, name)])
        coeff = reference[profile][(m, name)]
        records.append({
            "profile": profile, "n": n, "m": m, "field": field, "q": name,
            **comparison(coeff, avg, np.stack(obs)),
        })
    return records


def max_z(rows):
    return max(abs(item.get(key, 0.0)) for item in rows for key in ("z", "z_ratio"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = {
        "reference_draws": REF_DRAWS, "synthetic_draws": SYNTH_DRAWS,
        "real_draws_per_list": REAL_DRAWS,
        "combinations_checked": check_combinatorics(), "synthetic": [],
    }
    for n in LENGTHS:
        rows, estimates_by_profile = synthetic(n)
        if n == 12:
            reference12 = estimates_by_profile
        out["synthetic"].extend(rows)
    out["max_abs_z_synthetic"] = max_z(out["synthetic"])
    if out["max_abs_z_synthetic"] < 5:
        out["multi30k_val"] = real(args.cache, reference12)
        out["max_abs_z_real"] = max_z(out["multi30k_val"])
    out["passes"] = max(out["max_abs_z_synthetic"], out.get("max_abs_z_real", 5)) < 5
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for row in out["synthetic"]:
        if row["n"] == 12 and row["m"] in (12, 11, 9) and row["q"] == "identity":
            print(row["profile"], row["m"], row["relative_to_correct"], row["se_relative"])
    print(out["passes"], out["max_abs_z_synthetic"], out.get("max_abs_z_real"))


if __name__ == "__main__":
    main()
