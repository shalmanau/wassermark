"""Synthetic gate for complete 17-template detection under edits. See PLAN.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import ndtri
from scipy.stats import beta

from research.payload.canonical_controls import ranks
from research.payload_tail import geometry as geom
from research.payload_tail.readers import (
    A, CALIBRATION, EDITS, K, M, TRAIN, calibrated, channel, generate,
    linear, score, thresholds, train,
)
from wassermark.fractional import represent
from wassermark.payload import basis, rank_size

SEEDS = (62321, 62323, 62327)
SIZE = 2048
NULL_BOOKS = 16384
RHO = (.8, .5, .95)
METHODS = ("Q", "D")


def rivals(rng, n, m, size, fitted):
    out = np.empty((n, 2))
    for start in range(0, n, 64):
        here = out[start:start+64]
        tables = rng.standard_normal((len(here)*size, m, K))
        here[:] = score(tables, fitted).reshape(len(here), size, 2).max(axis=1)
    return out


def timing(m, fitted):
    rng = np.random.default_rng([62410, m])
    book = rng.standard_normal((M, K, 384))
    times = []
    for _ in range(250):
        x = rng.standard_normal((m, 384))
        t = process_time()
        u = represent(x, "U")
        y = u @ book.transpose(0, 2, 1)
        score(y, fitted)
        times.append((process_time()-t)*1000)
    return dict(median_ms=float(np.median(times[50:])), p95_ms=float(np.percentile(times[50:], 95)))


def calibration_summary(cut, draws, m):
    out = {}
    for j, a in enumerate(A):
        s = {}
        for i, method in enumerate(METHODS):
            fp = int(np.sum(draws[:, i] > cut[i, j]))
            low = beta.ppf(.025, fp, len(draws)-fp+1) if fp else 0
            high = beta.ppf(.975, fp+1, len(draws)-fp) if fp < len(draws) else 1
            s[method] = dict(threshold=float(cut[i, j]), fp=fp, rate=fp/len(draws),
                             binomial95=[float(low), float(high)])
        if m <= 12:
            size = rank_size(m)
            h = int(a*size/M)
            s["rank17"] = dict(allowed_rank=h, orbit=size, exact_any=1-(1-h/size)**M)
        out[str(a)] = s
    return out


def rank_events(y):
    n, m, _ = y.shape
    size = rank_size(m)
    tables = basis(m) @ y.transpose(0, 2, 1)
    r = np.concatenate([ranks(tables[i:i+64]) for i in range(0, n, 64)])
    # Censoring ranks above the largest allowed h cannot affect the following events.
    h = np.floor(np.array(A)*size/M).astype(int)
    eligible = r[:, None] <= h
    joint = eligible * ((1-r[:, None]/size)**(M-1))
    accepted = 1 - (~eligible) * (1-h/size)**(M-1)
    return np.stack((joint, accepted), axis=-1)


def events(y, competition, fitted, cut):
    z = linear(y)
    truth = score(y, fitted)
    out = {}
    for i, method in enumerate(METHODS):
        accepted = np.maximum(truth[:, i], competition[:, i])[:, None] > cut[i]
        joint = accepted & (truth[:, i] > competition[:, i])[:, None]
        out[method] = np.stack((joint, accepted), axis=-1).astype(float)
    if y.shape[1] <= 12:
        out["rank17"] = rank_events(y)
    for code in geom.BOOKS:
        out[code] = np.stack([np.column_stack((geom.joint(z, code, a), geom.accepted(z, code, a)))
                              for a in A], axis=1)
    for key, v in out.items():
        if not (v.shape == (len(y), len(A), 2) and np.all(v[:, :, 0] <= v[:, :, 1]+1e-10)):
            raise ArithmeticError(key)
    return out, z


def interval(x):
    delta = x.mean()
    half = ndtri(.9875)*x.std(ddof=1)/np.sqrt(x.size)
    return dict(mean=float(delta), ci975=[float(delta-half), float(delta+half)])


def summarize(repeats):
    pooled = {k: np.stack([e[0][k] for e in repeats]) for k in repeats[0][0]}
    z = np.stack([e[1] for e in repeats])
    out = {"linear_z_mean": float(z.mean())}
    for j, a in enumerate(A):
        row = {}
        for name, v in pooled.items():
            joint, any_hit = v[:, :, j].mean(axis=(0, 1))
            s = dict(joint=float(joint), any=float(any_hit), excess=float(any_hit-joint),
                     joint_by_seed=v[:, :, j, 0].mean(axis=1).tolist())
            if name in METHODS:
                for control in ("independent", "rank17"):
                    if control in pooled:
                        s["vs_"+control] = interval(v[:, :, j, 0]-pooled[control][:, :, j, 0])
            row[name] = s
        row["single_score_reference"] = float(np.mean(z > -ndtri(a/M)))
        out[str(a)] = row
    return out


def evaluate_length(m):
    fitted = train(m)
    cut = thresholds(calibrated(m, fitted))
    null_rng = np.random.default_rng([62317, m])
    nulls = rivals(null_rng, NULL_BOOKS, m, M, fitted)
    validation = calibration_summary(cut, nulls, m)
    speed = timing(m, fitted)
    trials = {edit: {str(r): [] for r in RHO} for edit in EDITS[m]}
    for seed in SEEDS:
        draw = generate(np.random.default_rng(seed), SIZE)
        competition = rivals(np.random.default_rng([seed, m, 1]), SIZE, m, M-1, fitted)
        for edit in EDITS[m]:
            for rho in RHO:
                result = events(channel(draw, rho, edit), competition, fitted, cut)
                trials[edit][str(rho)].append(result)
        print("completed", m, seed, flush=True)
    by_edit = {k: {r: summarize(t) for r, t in rr.items()} for k, rr in trials.items()}
    out = dict(m=m, train_count=TRAIN, calibration_count=CALIBRATION,
               seeds=list(SEEDS), trials_per_seed=SIZE, null_books=NULL_BOOKS,
               null=validation, time=speed, results=by_edit)
    if m == 9:
        key = str(A[0])
        main = by_edit["delete"]["0.8"][key]
        gate = {}
        for method in METHODS:
            d = main[method]
            gate[method] = dict(linear=d["vs_independent"]["mean"] >= .03,
                                rank=d["vs_rank17"]["mean"] >= .02,
                                lower=d["vs_rank17"]["ci975"][0] > 0,
                                fpr=validation[key][method]["rate"] <= .014,
                                speed=speed["median_ms"] <= 100)
            gate[method]["pass"] = all(gate[method].values())
        out["gate"] = gate
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--continue-if-positive", action="store_true")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    for m in EDITS:
        out = evaluate_length(m)
        (args.outdir / f"synthetic{m}.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
        if m == 9:
            print(out["gate"], flush=True)
            if not args.continue_if_positive or not any(g["pass"] for g in out["gate"].values()):
                return


if __name__ == "__main__":
    main()
