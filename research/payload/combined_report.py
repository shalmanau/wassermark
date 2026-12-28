"""Aggregate S1e counts, nominal levels and the three frozen comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from wassermark.evaluation import holm_adjust, mcnemar_exact, paired_delta
from .canonical_data import save
from .canonical_experiment import REFUSED
from .combined import ALPHAS, ATTACKS, CONFIRM, HELD, SEEDS
from .recase_report import rates, load


def compare(rank, baseline, targets):
    """Primary book, full German translation, 1%. All three comparisons."""
    outcomes = rank[:, 0, :, 1, 1, 0] == targets[:, None]
    reference = baseline[:, 0, 0, -1, 0, 1, 0] == targets
    combined = outcomes[:, -1]
    family = {}
    alternatives = {"live FPN": (reference, .05), "rank C": (outcomes[:, 0], .03),
                    "rank FP": (outcomes[:, 1], .02)}
    for label, (control, goal) in alternatives.items():
        obs = paired_delta(combined, control, range(HELD), seed=38235,
                           draws=10_000, confidence=1-.05/3)
        obs.update(mcnemar=mcnemar_exact(combined, control, range(HELD)), min_gain=goal)
        family[label] = obs
    pvals = holm_adjust([r["mcnemar"]["p"] for r in family.values()])
    for obs, p in zip(family.values(), pvals, strict=True):
        obs.update(holm=float(p), passed=bool(obs["delta"] >= obs["min_gain"]
                                             and obs["lo"] > 0 and p < .05))
    return family


def summarize(cache):
    folder = cache / "s1e"
    run = json.loads((folder / "run.json").read_text())
    with np.load(folder / "scores.npz", allow_pickle=False) as pack:
        y, t, n, truth = pack["y"], pack["latency"], pack["completed"], pack["truth"]
    old, targets, live = load(cache / "s1d" / "deu")
    if (hashlib.sha256(y.tobytes()).hexdigest() != run["decisions_sha256"] or
            run["observations_sha256"] != old["run"]["data_sha256"] or
            not np.array_equal(targets[:, 0], truth)):
        raise ValueError("the S1e observations have changed")
    if (run["seeds"], run["channels"], run["modes"], run["alpha"]) != (
            list(SEEDS), list(ATTACKS), list(CONFIRM), list(ALPHAS)):
        raise ValueError("incorrect S1e labels")
    if not np.all((y >= 0) & (y <= REFUSED)):
        raise ValueError("invalid S1e decision")
    stats = {}
    for si, seed in enumerate(SEEDS):
        stats[str(seed)] = {}
        for ai, alpha in enumerate(ALPHAS):
            by_attack = stats[str(seed)][str(alpha)] = {}
            for ci, attack in enumerate(ATTACKS):
                by_attack[attack] = {view: rates(y[:, si, vi, ci, :, ai], truth, True)
                                     for vi, view in enumerate(CONFIRM)}
    clock = {}
    for ci, attack in enumerate(ATTACKS):
        timing = t[:, :, :, ci, :]
        computed = n[:, :, :, ci, :]
        q = np.nanquantile(timing, [.5, .95])
        clock[attack] = dict(median_ms=float(q[0]), p95_ms=float(q[1]),
                             n=int((computed >= 0).sum()),
                             full_directions=float(computed[computed >= 0].mean()))
    family = compare(y, live, truth)
    first = stats["2027"]["0.01"]
    c, de, lost = [first[k]["FPN"] for k in ATTACKS]
    live_lost = float((live[:, 0, 0, -1, 1, 1, 0] == truth).mean())
    conditions = dict(
        clean=c["correct"]+c["refusals"] == c["n"], refusals=c["refusals"] <= .01*c["n"],
        fpr=max(de["fpr"], lost["fpr"]) <= .02,
        after_delete=lost["joint"] >= max(live_lost, first["de_delete"]["C"]["joint"]) - .03,
        live=family["live FPN"]["passed"], plain=family["rank C"]["passed"])
    passed = all(conditions.values())
    return dict(run=run, rank17=stats, family=family, gating=conditions, passed=passed,
                noun_specific=passed and family["rank FP"]["passed"], timing=clock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = summarize(args.cache)
    save(args.output, output)
    for k in ("timing", "family", "gating"):
        print(k, output[k])
    for seed, row in output["rank17"].items():
        for attack, methods in row["0.01"].items():
            print(seed, attack, {m: (r["correct"], r["detections"], r["null_alarms"])
                                 for m, r in methods.items()})
