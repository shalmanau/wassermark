"""H6b. Bounds and exact moments on the *same* 480 development IDs as H6a.

Small Gram matrices suffice to simulate a random key's score distribution.
These factorizations depend on entire paired pools. They do not constitute a
blind fixed-key detector, which would require a shared global feature map.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri

from wassermark.contrast import _vertices, winner_moments

FAMILIES = ("residual", "cca_mono")
M, N = 4, 12
P = np.concatenate([np.eye(M), (np.eye(M)[1:] + np.eye(M)[0]) / 2, np.ones((1, M)) / M])
ALPHAS = (0.01, 0.001)
PHI_ZERO = 1 / np.sqrt(2 * np.pi)
PHI_ONE = PHI_ZERO * np.exp(-0.5)
DRAWS = 4096


def unit(x):
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.min(lengths) < 1e-12:
        raise ArithmeticError("cannot normalize a vanishing feature")
    return x / lengths


def frame(x, y):
    """Align the source/translation coordinates of four independent kernels."""
    k = len(x)
    merged = np.concatenate([x, y])
    unique, ix = np.unique(merged, axis=0, return_inverse=True)
    # Merge identical inputs before eigh so the first-duplicate rule remains exact.
    ix = ix.reshape(-1)
    gram = unique @ unique.T
    features = np.zeros((2 * k, 2 * k * M, M))
    for j in range(M):
        kernel = gram ** (j + 1)
        s, q = np.linalg.eigh(kernel)
        factor = q * np.sqrt(np.where(s > 1e-12, s, 0))
        if np.max(np.abs(factor @ factor.T - kernel)) > 1e-9:
            raise ArithmeticError("invalid kernel factor")
        start = 2 * k * j
        features[:, start:start + len(s), j] = factor[ix]
    check = features.transpose(0, 2, 1) @ features
    if np.max(np.abs(check - np.eye(M))) > 1e-9:
        raise ArithmeticError("channel features are not orthonormal")
    return features[:k], features[k:]


def second(a):
    """L_j = E[(zz' - I) 1{j wins}], computed by a second boundary integral."""
    keep = _vertices(a)
    out = np.zeros((len(a), a.shape[1], a.shape[1]))
    for j, k in combinations(keep, 2):
        direction = unit(a[j] - a[k])
        # On the equality plane j and k coincide. Retain the joint point first.
        other = [r for r in keep if r != j and r != k]
        plane = a[[j, *other]]
        projected = plane - np.outer(plane @ direction, direction)
        face = winner_moments(projected)[0]
        term = PHI_ZERO * np.outer(face, direction)
        out[j] += term
        out[k] -= term
    if np.max(np.abs(out - out.transpose(0, 2, 1))) > 1e-9:
        raise ArithmeticError("a second moment is asymmetric")
    if np.max(np.abs(out.sum(axis=0))) > 1e-9 or np.max(np.abs(np.trace(out, axis1=1, axis2=2))) > 1e-9:
        raise ArithmeticError("second moment conservation failed")
    return (out + out.transpose(0, 2, 1)) / 2


def first(a, u):
    return np.einsum("kd,kdh->h", winner_moments(a), u)


def moments(a, u):
    """Return one position's mean, Cov-I, and worst overlap with the choice span."""
    c = first(a, u)
    h = (u.transpose(0, 2, 1) @ second(a) @ u).sum(0) - np.outer(c, c)
    _, s, vt = np.linalg.svd(a - a[:1], full_matrices=False)
    threshold = np.finfo(float).eps * max(a.shape) * s[0]
    basis = vt[s > threshold]
    overlap = basis @ u
    loss = float(np.linalg.eigvalsh(overlap.transpose(0, 2, 1) @ overlap).max())
    if not -1e-9 <= loss <= 1 + 1e-9 or np.linalg.eigvalsh(h).min() + loss < -1e-9:
        raise ArithmeticError("invalid independent-noise lower bound")
    return c, h, min(1., max(0., loss))


def interval(q, s2, mean, variance):
    """Taylor envelope around the convolution with independent Gaussian noise."""
    if s2 <= 1e-12:
        return 0., 1.
    center = ndtr((mean - q) / np.sqrt(s2))
    error = PHI_ONE * max(0., variance - s2) / (2 * s2)
    return max(0., float(center - error)), min(1., float(center + error))


def envelope(rows, t, alpha):
    q = -ndtri(alpha)
    c = sum(row[0] for row in rows) / np.sqrt(len(rows))
    h = sum(row[1] for row in rows) / len(rows)
    s2 = 1 - np.mean([row[2] for row in rows])
    mu = t @ c
    variance = 1 + t @ h @ t
    lo, hi = interval(q, s2, mu, variance)
    upper = interval(q, s2, np.linalg.norm(c), 1 + np.linalg.eigvalsh(h).max())[1]
    if hi > upper + 1e-9:
        raise ArithmeticError("fixed readout exceeds the class bound")
    return dict(mean=float(mu), variance=float(variance), s2=float(s2),
                fixed_lo=lo, fixed_hi=hi, upper=upper)


def general_upper(k, n, alpha):
    """Union bound at a slot, then convolve upward-rounded, truncated normals."""
    grid = np.arange(801) / 100
    tails = np.minimum(1., k * ndtr(-grid))
    mass = tails[:-1] - tails[1:]
    total = np.array([1.])
    for _ in range(n):
        total = np.convolve(total, mass)
    test = np.arange(len(total)) + n >= -ndtri(alpha) * np.sqrt(n) * 100
    return min(1., float(total[test].sum() + n * tails[-1]))


def verify():
    rng = np.random.default_rng(35689)
    results = {}
    for case, k in (("two", 2), ("three", 3), ("four", 4), ("duplicate", 4)):
        x, y = unit(rng.normal(size=(2, k, 6)))
        if case == "duplicate":
            x[1] = x[0]
        xx, u = frame(x, y)
        a = xx @ np.sqrt(P[-1])
        c, h, loss = moments(a, u)
        if k == 2:
            assert np.max(np.abs(h + np.outer(c, c))) < 1e-9
        if case == "duplicate":
            assert np.all(a[0] == a[1])
            assert not winner_moments(a)[1].any() and not second(a)[1].any()
        z = rng.normal(size=(60_000, a.shape[1]))
        winners = (z @ a.T).argmax(axis=1)
        data = np.einsum("bd,bdh->bh", z, u[winners])
        products = data[:, :, None] * data[:, None, :]
        targets = (c, np.eye(M) + h + np.outer(c, c))
        record = {"loss": loss}
        for name, draws, target in zip(("first", "second"), (data, products), targets, strict=True):
            se = draws.std(axis=0, ddof=1) / np.sqrt(len(draws))
            err = float(np.max(np.abs(draws.mean(0) - target) / se))
            if err > 5:
                raise ArithmeticError(f"{case} {name} mismatch of {err:g} standard errors")
            record[name + "_max_abs_z"] = err
        results[case] = record
    for alpha in ALPHAS:
        for k in (2, 4):
            assert k * alpha <= general_upper(k, 1, alpha) <= k * alpha + 0.002
    return results


def all_frames(model, rows):
    source = unit(model.proposed(rows["en"], rows["len_en"]))
    target = unit(model.observed(rows["de"], rows["len_de"]))
    return [frame(x, y) for x, y in zip(source, target, strict=True)]


def candidates(pools, param):
    return [(x @ np.sqrt(param), y) for x, y in pools]


def simulate(pairs, t, controls, k):
    rng = np.random.default_rng(66274)
    scores = []
    null = []
    for i in range(len(pairs) // N):
        sl = slice(i * N, (i + 1) * N)
        a = np.stack([x for x, _ in pairs[sl]])
        u = np.stack([y @ t for _, y in pairs[sl]])
        assert a.shape == u.shape == (N, k, 2 * k * M)
        z = rng.normal(size=(DRAWS, N, a.shape[-1]))
        winners = np.einsum("bnd,nkd->bnk", z, a).argmax(axis=-1)
        vals = np.einsum("bnd,nkd->bnk", z, u)
        score = np.take_along_axis(vals, winners[..., None], axis=-1)[..., 0]
        scores.append(score.sum(axis=-1) / np.sqrt(N))
        null.append(vals[:, np.arange(N), controls[sl]].sum(axis=-1) / np.sqrt(N))
    a, b = np.stack(scores), np.stack(null)
    result = {
        "lists": len(a), "draws_per_list": DRAWS, "n": int(a.size),
        "mean": float(a.mean()), "variance_within": float(a.var(axis=1, ddof=1).mean()),
    }
    for alpha in ALPHAS:
        tp, fp = a > -ndtri(alpha), b > -ndtri(alpha)
        result[alpha] = {
            "tpr": float(tp.mean()), "fpr": float(fp.mean()), "tp": int(tp.sum()),
            "fp": int(fp.sum()), "tpr_by_list": tp.mean(axis=1).tolist(),
        }
    return result


def bounds(pairs, t):
    rows = [moments(a, u) for a, u in pairs]
    center = np.mean([r[0] for r in rows], axis=0)
    result = {
        "mu": float(center @ t),
        "max_test_mean": float(np.linalg.norm(center)),  # descriptive, not fitted
    }
    for alpha in ALPHAS:
        summaries = [envelope(rows[i*N:(i+1)*N], t, alpha) for i in range(len(rows)//N)]
        result[alpha] = {
            k: float(np.mean([row[k] for row in summaries])) for k in summaries[0]
        }
    return result


def fit_and_measure(data, train_ids, held_ids, k, h6a):
    from pilot import model_for, subset

    train, held = subset(data, train_ids, k), subset(data, held_ids, k)
    controls = np.random.default_rng(28117).integers(k, size=480)[held_ids]
    models, choices = {}, []
    # Freeze all channels and choose one policy on the 320 training IDs.
    for family in FAMILIES:
        models[family] = model_for(train, family)
        pools = all_frames(models[family], train)
        for param in P:
            center = np.mean([first(a, u) for a, u in candidates(pools, param)], axis=0)
            choices.append({
                "family": family, "p": param.tolist(), "train_mean": float(np.linalg.norm(center)),
                "t": unit(center).tolist(),
            })
    winner = max(range(len(choices)), key=lambda j: choices[j]["train_mean"])
    # The upper envelopes concern all 16 generators. Simulate just the frozen one.
    features = {name: all_frames(model, held) for name, model in models.items()}
    for index, record in enumerate(choices):
        pairs = candidates(features[record["family"]], np.asarray(record["p"]))
        t = np.asarray(record["t"])
        record["test"] = bounds(pairs, t)
        if index == winner:
            sim = simulate(pairs, t, controls, k)
    ceiling = {alpha: max(row["test"][alpha]["upper"] for row in choices) for alpha in ALPHAS}
    mono = h6a["folds"]["2"]["k"][str(k)]
    mono_mu = mono["methods"]["cca_mono"]["mu"]["de"]
    mono_rate = mono["simulation"]["cca_mono"]["de"]["0.01"]["simulated"]["tpr"]
    mu = choices[winner]["test"]["mu"]
    rate = sim[0.01]["tpr"]
    tests = {
        "mean": mu >= .30, "improvement": mu >= mono_mu + .04,
        "detection": rate >= .10, "against_mono": rate >= mono_rate + .02,
    }
    return {
        "candidates": choices, "winner": winner, "sim": sim, "upper_class": ceiling,
        "max_class_mean": max(row["test"]["max_test_mean"] for row in choices),
        "control": {"mono_mu": mono_mu, "mono_tpr": mono_rate},
        "delta": {"mean": float(mu - mono_mu), "tpr": float(rate - mono_rate)},
        "requirements": tests, "promote": bool(all(tests.values())) if k == 4 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, default=Path(__file__).with_name("pilot.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = verify()
    print("synthetic checks", checks, flush=True)
    from pilot import load, split, SOURCE_SHA
    data, groups = load(args.asset, args.cache)
    train_ids, held_ids = split(groups, 2)
    h6a = json.loads(args.pilot.read_text())
    assert h6a["source_sha"] == SOURCE_SHA
    assert np.array_equal(held_ids, h6a["folds"]["2"]["heldout_ids"])
    out = {
        "source_sha": SOURCE_SHA, "synthetic": checks,
        "train_n": len(train_ids), "held_n": len(held_ids), "k": {},
    }
    for k in (4, 2):
        start = process_time()
        report = fit_and_measure(data, train_ids, held_ids, k, h6a)
        report["general_upper"] = {
            n: {alpha: general_upper(k, n, alpha) for alpha in ALPHAS}
            for n in (1, 4, 8, 12, 16, 24)
        }
        report["cpu_seconds"] = process_time() - start
        out["k"][k] = report
        print(k, report["candidates"][report["winner"]], flush=True)
        print(k, report["sim"], report["upper_class"], report["requirements"], flush=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
