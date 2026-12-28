"""Recompute the preregistered P1 gates directly from count tables."""

import argparse
import json
from pathlib import Path

import numpy as np

from .experiment import CHANNELS, METHODS, METRICS, REPS, SEEDS
from .prepare import write_json


def summarize(raw):
    assert raw["seeds"] == list(SEEDS) and raw["reps"] == REPS
    docs = raw["articles"]
    m = len(docs)
    n = REPS * len(SEEDS)
    assert m == 8

    def v(name, channel, field):
        return np.array([a["results"][name][channel][field] for a in docs])

    def sample(name, channel, field):
        return v(name, channel, field).mean(axis=1) / REPS

    def metric(name, key):
        return float(np.mean([d["quality"][name][key] for d in docs]))

    quality = {name: {key: metric(name, key) for key in METRICS} for name in docs[0]["quality"]}
    scores = {}
    delta = {}
    idx = np.random.default_rng(91105).integers(m, size=(5000, m))
    for name in METHODS:
        by_channel = {}
        for channel in CHANNELS:
            row = {field: float(sample(name, channel, field).mean()) for field in
                   ("t0.01", "f0.01", "t0.001", "f0.001")}
            row["t_mean"] = float(v(name, channel, "t_mean").mean())
            row["f_mean"] = float(v(name, channel, "f_mean").mean())
            row["exact"] = float(v(name, channel, "t_exact").mean() / n)
            row["f_exact"] = float(v(name, channel, "f_exact").mean() / n)
            if name == "two":
                row["bit"] = float(sample(name, channel, "bit").mean())
                row["bit_joint"] = float(sample(name, channel, "bit_joint").mean())
                row["t_by_series"] = (v(name, channel, "t0.01").mean(axis=0)/REPS).tolist()
                row["t_by_article"] = sample(name, channel, "t0.01").tolist()
            if "theory" in docs[0]["results"][name][channel]:
                row["theory"] = float(v(name, channel, "theory").mean())
                row["ideal"] = float(v(name, channel, "ideal").mean())
                row["se"] = float(np.linalg.norm(v(name, channel, "t_se")) / m)
                row["z_error"] = float((row["t_mean"] - row["theory"]) / row["se"])
            assert 0 <= row["t0.001"] <= row["t0.01"] <= 1
            assert 0 <= row["f0.001"] <= row["f0.01"] <= 1
            if channel == "ref12":
                assert row["t0.01"] == row["f0.01"]
            by_channel[channel] = row
        scores[name] = by_channel
        diff = sample("two", "de", "t0.01") - sample(name, "de", "t0.01")
        lo, hi = np.quantile(diff[idx].mean(axis=1), [.025, .975])
        delta[name] = dict(mean=float(diff.mean()), lo=float(lo), hi=float(hi))
    result = scores["two"]["de"]
    q0, q1 = quality["uniform"], quality["two"]
    gates = dict(tpr=result["t0.01"] >= 0.1, fpr=result["f0.01"] <= 0.02,
                 vs_raw=delta["raw"]["mean"] >= 0.02 and delta["raw"]["lo"] > 0,
                 vs_past=delta["past"]["mean"] > 0,
                 vs_semfield=delta["semfield"]["mean"] > 0,
                 vs_trait=delta["trait_pos"]["mean"] > 0,
                 length=abs(q1["words"] / q0["words"] - 1) <= 0.05,
                 dice=abs(q1["dice"]-q0["dice"]) <= .02,
                 numbers=abs(q1["numbers"]-q0["numbers"]) <= .02,
                 adjacent=abs(q1["adjacent_cos"]-q0["adjacent_cos"]) <= .02)
    timing = {name: {metric: float(np.mean([d["timing"][name][metric] for d in docs]))
                     for metric in ("embed_cpu_ms", "read_cpu_ms")} for name in METHODS}
    return dict(passed=all(gates.values()), gates=gates, scores=scores, de_delta=delta,
                quality=quality, timing=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text())
    out = summarize(raw)
    write_json(args.output, out)
    print("Gates", out["gates"])
    print("TPR, percentage, followed by FPR on DE. Channels", CHANNELS)
    for name, rows in out["scores"].items():
        print(name, *(round(rows[c]["t0.01"]*100, 2) for c in CHANNELS),
              round(rows["de"]["f0.01"]*100, 2))
    print("Quality of unmarked selected, marked", out["quality"]["uniform"], out["quality"]["two"])
    print("DE differences", out["de_delta"])
    print("P1", out["scores"]["two"])
    print("Measured seconds", raw["encoding"], raw["cpu_s"], raw["wall_s"])


if __name__ == "__main__":
    main()
