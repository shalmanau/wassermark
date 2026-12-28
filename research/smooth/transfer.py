"""H5d: explicitly score known correspondences, never a deployment detector."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from pilot import edits
from wassermark.assignment import transform
from wassermark.smooth import smooth_root


N = 12
PROFILES = ("iid", "ma1")
CHANGES = ("clean", "adjacent", "distant", "shuffle")
REF_DRAWS, SYNTH_DRAWS, PILOT_DRAWS = 40_000, 20_000, 128
REF_SEED, SYNTH_SEED, PILOT_SEED = 184003, 187123, 190711


def changes():
    """A permutation maps an original slot number to the edited slot number."""
    identity = np.arange(N)
    near = []
    for starts in combinations(range(N - 1), 3):
        if min(np.diff(starts)) == 1:
            continue
        p = identity.copy()
        for j in starts:
            p[[j, j + 1]] = p[[j + 1, j]]
        near.append(p)
    assert len(near) == 84
    far = identity.copy()
    for j in (0, 2, 4):
        far[[j, j + 6]] = far[[j + 6, j]]
    return identity, np.stack(near), far


def optimal(scores):
    """For each batch element, return a vector of slot numbers in source-ID order."""
    return np.stack([linear_sum_assignment(s, maximize=True)[1] for s in scores])


def matched(scores, positions):
    """Reorder rows into their assigned slots. Now row j contains S_{M^{-1}(j),:}."""
    return np.take_along_axis(scores, positions.argsort(axis=1)[..., None], axis=1)


def se(samples):
    return samples.std(axis=0, ddof=1) / np.sqrt(len(samples))


def z_stat(mean, sd):
    return np.divide(mean, sd, out=np.zeros_like(mean), where=sd > 1e-14)


def reference():
    """Integrate Q exactly. Sample only the iid normals Z."""
    identity, near, far = changes()
    eye = np.eye(N)
    q = np.stack([eye, eye[near].mean(axis=0), eye[far], np.ones((N, N)) / N])
    rng = np.random.default_rng(REF_SEED)
    drivers = rng.standard_normal((REF_DRAWS, N, N))
    drivers = (drivers - drivers.mean(axis=1, keepdims=True)) / np.sqrt(1 - 1 / N)
    results, arrays = {}, {}
    for profile in PROFILES:
        scores = drivers @ smooth_root(N, profile)
        rows = matched(scores, optimal(scores))
        d = rows.mean(axis=0)
        values = np.einsum("bij,qij->bq", rows, q)
        assert np.allclose(values.mean(axis=0), (q * d).sum(axis=(1, 2)))
        assert np.max(np.abs(values[:, 3])) < 1e-10
        assert np.all(np.max(values[:, 1:] - values[:, :1], axis=1) <= 1e-9)
        expected = values.mean(axis=0)
        stderr = se(values)
        ratios = expected / expected[0]
        if profile == "iid":
            target = np.array([1.0, 5 / 11, 5 / 11, 0.0])
            deviations = values - target * values[:, :1]
            assert np.all(np.abs(deviations.mean(axis=0)) < 5 * se(deviations) + 1e-12)
        results[profile] = {
            "expected_sum": expected.tolist(), "se": stderr.tolist(),
            "retained": ratios.tolist(), "mean_matrix": d.tolist(),
        }
        arrays[profile] = values
    diff = arrays["ma1"] - arrays["iid"]
    assert np.mean(arrays["iid"][:, 0]) / np.sqrt(2) <= np.mean(arrays["ma1"][:, 0]) <= np.mean(arrays["iid"][:, 0])
    shift = np.subtract(results["ma1"]["retained"], results["iid"]["retained"])
    gain = diff.mean(axis=0)
    results["ma1_minus_iid"] = {
        "expected_sum": gain.tolist(), "paired_se": se(diff).tolist(),
        "retained": shift.tolist(),
        "practical_gain": ((shift >= 0.10) & (gain >= 1)).tolist(),
    }
    return results


def synthetic():
    b = (np.eye(N) - np.ones((N, N)) / N) / np.sqrt(1 - 1 / N)
    basis = np.concatenate([b, np.zeros_like(b)], axis=1)
    orth = np.concatenate([np.zeros_like(b), b], axis=1)
    variants = {}
    for c in (1.0, 0.4, 0.0, -0.4):
        variant = c * basis + np.sqrt(1 - c * c) * orth
        variants[f"cos_{c:g}"] = variant
        assert np.allclose((variant * basis).sum(axis=1), c, atol=1e-12)
    partial = variants["cos_0.4"].copy()
    partial[[1, 5, 9]] = 0
    variants["cos_0.4_delete"] = partial
    return [(basis, variants)]


def real(cache):
    masks = edits()[0]
    x = {
        lang: np.load(cache / (lang + ".npy"))[:84 * N].reshape(84, N, -1)
        for lang in ("en", "de", "fr", "alt")
    }
    rows = []
    for i, mask in enumerate(masks):
        keep = np.ones(N, dtype=bool)
        keep[mask] = False
        variants = {lang: transform(f[i]) for lang, f in x.items()}
        for lang in ("en", "de"):
            observed = transform(x[lang][i, keep])
            assert observed is not None
            b = np.zeros_like(variants[lang])
            b[keep] = observed
            variants["delete_" + lang] = b
        assert all(v is not None for v in variants.values())
        rows.append((variants["en"], variants))
    return rows


def check(rows, draws, seed, ref):
    """Simulate each d-dimensional key and solve the assignment again.

    Independent key and edit draws per fixed list. For K deletions B' contains
    m whitened rows and n-m zeros indexed by the removed source IDs.
    """
    identity, near, far = changes()
    rng = np.random.default_rng(seed)
    q_rng = np.random.default_rng([seed, 1])
    labels = list(rows[0][1])
    cos = []
    observations = {p: [] for p in PROFILES}
    for b, variants in rows:
        other = np.stack([variants[name] for name in labels])
        cos.append((other * b).sum(axis=(1, 2)) / N)
        data = np.vstack([b, *other])
        drivers = rng.standard_normal((draws, b.shape[1], N))
        shuffle = q_rng.random((draws, N)).argsort(axis=1)
        q = np.stack([
            np.broadcast_to(identity, (draws, N)), near[q_rng.integers(len(near), size=draws)],
            np.broadcast_to(far, (draws, N)), shuffle,
        ], axis=1)
        for profile in PROFILES:
            key = drivers @ smooth_root(N, profile)
            full = (data @ key).reshape(draws, len(variants) + 1, N, N)
            positions = optimal(full[:, 0])
            dest = np.take_along_axis(q, positions[:, None, :], axis=2)
            observed = np.take_along_axis(
                full[:, 1:, None, :, :], dest[:, None, :, :, None], axis=-1,
            )[..., 0].sum(axis=-1)
            observations[profile].append(observed)
    r = np.mean(cos, axis=0)
    result = {
        "lists": len(rows), "draws_per_list": draws, "seed": seed,
        "r": dict(zip(labels, r.tolist(), strict=True)),
    }
    worst = 0.0
    for profile in PROFILES:
        x = np.stack(observations[profile])
        actual = x.mean(axis=(0, 1))
        predicted = np.outer(r, ref[profile]["expected_sum"])
        # Estimated variance for an average of independent, stratified
        # Monte Carlo means. Documents and variants stay fixed.
        variance = x.var(axis=1, ddof=1).sum(axis=0) / (draws * len(rows)**2)
        sd = np.sqrt(variance + np.outer(r, ref[profile]["se"])**2)
        residual = actual - predicted
        assert np.all(np.abs(residual[sd <= 1e-14]) <= 1e-12)
        zs = z_stat(residual, sd)
        worst = max(worst, float(np.max(np.abs(zs))))
        result[profile] = {
            label: {
                "observed": actual[i].tolist(), "predicted": predicted[i].tolist(),
                "se_diff": sd[i].tolist(), "z": zs[i].tolist(),
            }
            for i, label in enumerate(labels)
        }
    result["max_abs_z"] = worst
    result["passes"] = worst < 5
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="directory with pilot EN, DE, FR and alt arrays")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ref = reference()
    result = {
        "changes": CHANGES, "n": N, "reference_seed": REF_SEED,
        "reference_draws": REF_DRAWS, "reference": ref,
    }
    result["synthetic"] = check(synthetic(), SYNTH_DRAWS, SYNTH_SEED, ref)
    if result["synthetic"]["passes"]:
        result["multi30k_val"] = check(real(args.cache), PILOT_DRAWS, PILOT_SEED, ref)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for profile in ref:
        print(profile, ref[profile]["expected_sum"], ref[profile]["retained"])
    for dataset in ("synthetic", "multi30k_val"):
        if dataset in result:
            print(dataset, result[dataset]["max_abs_z"], result[dataset]["passes"])


if __name__ == "__main__":
    main()
