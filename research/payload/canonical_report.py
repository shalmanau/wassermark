"""Public aggregate counts for fixed-book S1c. No text or directions are stored."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from wassermark.evaluation import paired_delta, rate
from .canonical_data import LANGUAGES, SIZE, save
from .canonical_experiment import SEEDS, ALPHAS, TESTS, CONDITIONS, MISS, TIE, REFUSED


def describe(row, correct, timing):
    null, positive = row.T
    accepted = (positive < MISS) | (positive == TIE)
    alarms = (null < MISS) | (null == TIE)
    exact = positive == correct
    numeric = correct < 16
    data = dict(n=len(correct), refusals=int((positive == REFUSED).sum()),
                ambiguous=int((positive == TIE).sum()), null_ambiguous=int((null == TIE).sum()),
                numeric_n=int(numeric.sum()), numeric_correct=int(exact[numeric].sum()),
                service_n=int((~numeric).sum()), service_correct=int(exact[~numeric].sum()),
                wrong=int((accepted & ~exact & (positive != TIE)).sum()),
                error_among_accepted=1-float(exact.sum()/accepted.sum()) if accepted.any() else None,
                mark_cpu_ms=float(np.median(timing[:, 0])), read_cpu_ms=float(np.median(timing[:, 1])),
                mark_p95_ms=float(np.quantile(timing[:, 0], .95)),
                read_p95_ms=float(np.quantile(timing[:, 1], .95)))
    for measure, sample in (("tpr", accepted), ("joint", exact), ("fpr", alarms)):
        r = rate(int(sample.sum()), len(sample))
        data[measure] = r["estimate"]
        for key in ("k", "lo", "hi", "upper_one_sided"):
            data[measure + "_" + key] = r[key]
    assert data["tpr_k"] == data["joint_k"] + data["ambiguous"] + data["wrong"]
    return data, exact


def analyze(folder):
    record = json.loads((folder / "run.json").read_text())
    path = folder / "decisions" / record["experiment"] / "all.npz"
    with np.load(path, allow_pickle=False) as pack:
        y, t, truth = pack["decisions"], pack["times"], pack["truth"]
        record["cpu_s"] = float(pack["cpu_s"])
    if hashlib.sha256(y.tobytes()).hexdigest() != record["decisions_sha256"]:
        raise ValueError("input decisions changed")
    if (record["seeds"], record["conditions"], record["tests"], record["alphas"]) != (
            list(SEEDS), list(CONDITIONS), list(TESTS), list(ALPHAS)):
        raise ValueError("input labels changed")
    out, diffs = [], []
    for si, seed in enumerate(SEEDS):
        for ci, channel in enumerate(CONDITIONS):
            for ai, alpha in enumerate(ALPHAS):
                paired = {}
                base = dict(lang=folder.name, seed=seed, channel=channel, alpha=alpha)
                for ti, name in enumerate(TESTS):
                    scores, paired[name] = describe(y[si, :, ti, ci, :, ai], truth, t[si, :, ti])
                    out.append(dict(**base, method=name, **scores))
                for a, b in (("live", "raw17"), ("rank17", "live")):
                    diff = paired_delta(paired[a], paired[b], range(SIZE), seed=38223, draws=5000)
                    diff["bootstrap_seed"] = diff.pop("seed")
                    diffs.append(dict(**base, left=a, right=b, **diff))
    return record, out, diffs


def gates(rows, contrasts):
    core = [r for r in rows if r["lang"] == "rus" and r["seed"] == 2027 and r["alpha"] == 0.01]
    metrics = {(r["method"], r["channel"]): r for r in core}
    delta = {(r["left"], r["channel"]): r for r in contrasts
             if r["lang"] == "rus" and r["seed"] == 2027 and r["alpha"] == 0.01}
    clean, trans, lost = [metrics["live", c] for c in ("en", "trans", "trans_delete")]
    improve = delta["live", "trans_delete"]
    upgrade = delta["rank17", "trans_delete"]
    tests = dict(clean=clean["joint_k"] == clean["n"]-clean["refusals"],
                 few_refusals=clean["refusals"] <= .01*clean["n"],
                 trans=trans["joint"] >= .65, lost=lost["joint"] >= .20,
                 fpr=max(trans["fpr"], lost["fpr"]) <= .02)
    return dict(live=tests, passed=all(tests.values()),
                gain_vs_raw=improve["delta"] >= .05 and improve["lo"] > 0,
                rank_candidate=(upgrade["delta"] >= .05 and upgrade["lo"] > 0 and
                                delta["rank17", "trans"]["delta"] >= -.03))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    records, rows, diffs = {}, [], []
    for lang in args.languages:
        rec, out, delta = analyze(args.cache / lang)
        records[lang] = rec
        rows.extend(out)
        diffs.extend(delta)
    check = gates(rows, diffs) if "rus" in records else None
    save(args.results / "canonical.json", dict(gates=check, runs=records))
    write_csv(args.results / "canonical.csv", rows)
    write_csv(args.results / "canonical_deltas.csv", diffs)
    print(check)
    for r in rows:
        if r["seed"] == 2027 and r["alpha"] == 0.01:
            print(*(r[k] for k in ("lang", "method", "channel", "joint_k", "tpr_k", "fpr_k")))


if __name__ == "__main__":
    main()
