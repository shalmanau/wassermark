"""Score a previously frozen H2d forecast against a completed H2b run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def compare(prediction, actual):
    score = prediction["methods"]
    methods = sorted(score)
    if set(methods) != set(actual):
        raise ValueError("Method identities differ")
    x = np.array([score[name]["mean_r"] for name in methods])
    y = np.array([actual[name]["d"] for name in methods])
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Nonfinite score")
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(defined=False)
    unique = (np.sum(x == x.max()) == 1 and np.sum(y == y.max()) == 1)
    return dict(defined=True, spearman=float(spearmanr(x, y).statistic),
                leader_matches=bool(unique and x.argmax() == y.argmax()),
                actual_order=[methods[i] for i in np.argsort(-y, kind="stable")])


def evaluate(forecast, report):
    if forecast["seed_keys"] != [17, 43, 101] or forecast["n_sources"] != 48:
        raise ValueError("Wrong keys or source count in forecast")
    actual = report["summary"]
    if actual["quality"]["clean"]["n"] != 288:
        raise ValueError("Expected 288 independent paired questions")
    checks = {}
    for name in ("de", "en_de", "raw_de", "en", "cut"):
        pred = forecast["predictions"][name]
        view = name if name in ("en", "cut") else "de"
        checks[name] = compare(pred, actual["views"][view]) if pred["defined"] else dict(defined=False)
    central, naive = checks["de"], checks["en_de"]
    if not central["defined"] or not naive["defined"] or not actual["check"]["kl_gate"]:
        return dict(assessable=False, results=checks)
    passed = central["leader_matches"] and central["spearman"] >= .8 - 1e-12
    gain = central["spearman"] - naive["spearman"]
    return dict(assessable=True, results=checks, primary_pass=passed, gain_vs_naive=gain,
                added_value=passed and gain >= .2 - 1e-12 and forecast["predictions"]["de"]["stable"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("forecast", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = evaluate(json.loads(args.forecast.read_text()), json.loads(args.report.read_text()))
    for name in ("forecast", "report"):
        result[name+"_sha256"] = hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)
