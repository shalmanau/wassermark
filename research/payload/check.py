"""Audit saved S1 aggregates. No corpus required."""
from __future__ import annotations

import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import math


ROOT = Path(__file__).parent / "results"
ALPHAS = (.01, .001)
CARRIERS = ("smooth", "trend", "step", "left")
LABELS = ("en", "de", "fr", "alt", "delete", "de_delete", "shuffle", "adj", "de_adj",
          "en_keep8", "de_keep8", "en_keep6", "de_keep6")
CODES = ("paired", "independent", "signs")
SEEDS = ("2027", "2039", "2053")
METRICS = ("fer", "ber", "detect", "joint", "fpr", "skip_null", "skip_pos")


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    return abs(a - b) < 1.e-11


def key(row):
    return (row["carrier"], row["label"], row["code"], int(row["bits"]), float(row["alpha"]))


def verify(row):
    _, label, code, b, alpha = key(row)
    width = 2 ** b
    n = int(row["n"])
    assert n == (16128 if row["seed"] == "all" else 5376)
    rates = {k:float(row[k]) for k in METRICS}
    for v in rates.values():
        assert 0 <= v <= 1
    assert close(n * rates["fpr"], round(n*rates["fpr"]))
    assert rates["skip_null"] == rates["skip_pos"] == 0
    assert rates["joint"] <= min(1 - rates["fer"], rates["detect"]) + 1e-12
    if rates["detect"]:
        assert close(float(row["wrong_accepted"]), 1 - rates["joint"] / rates["detect"])
    else:
        assert row["wrong_accepted"] == ""
    assert close(float(row["bits_per_item"]), b/12)
    assert close(float(row["useful_bits"]), b*(1 - rates["fer"]))
    assert close(float(row["useful_detected_bits"]), b * rates["joint"])
    if code == "independent":
        assert close(rates["ber"], rates["fer"] * width / (2*(width-1)))
    if code == "paired":
        assert rates["fer"]/2 - 1e-12 <= rates["ber"] <= rates["fer"] + 1e-12
    # Finite-sample consistency check with a five-SE margin, not a proof.
    m = 6 if label.endswith("keep6") else 8 if label.endswith("keep8") else 9 if label.endswith("delete") else 12
    bound = min(1., alpha * (1 if label == "shuffle" else math.factorial(m)) / width)
    assert rates["joint"] <= bound + 5.0*math.sqrt(bound * (1 - bound) / n) + 1/n


def check():
    meta = json.loads((ROOT / "pilot.json").read_text())
    for name, digest in meta["sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    all_rows = read(ROOT / "summary.csv")
    seeds = read(ROOT / "by_seed.csv")
    means = {key(r): r for r in all_rows}
    single = {(key(r), r["seed"]): r for r in seeds}
    assert len(means) == len(all_rows) == 2496
    assert len(single) == len(seeds) == 936
    for row in all_rows + seeds:
        verify(row)
    for k in product(CARRIERS, LABELS, CODES, range(1,9), ALPHAS):
        row = means[k]
        other = means[k[:-1] + (.001,)]
        assert all(close(float(row[v]), float(other[v])) for v in ("fer", "ber"))
        if k[3] == 4:
            for v in METRICS:
                assert close(float(row[v]), sum(float(single[k, s][v]) for s in SEEDS) / len(SEEDS))
    for label, item in meta["main"].items():
        row = means["smooth", label, "paired", 4, .01]
        assert all(close(float(row[v]), item[v]) for v in METRICS)
    print("S1 summary and per-seed rows checked", len(all_rows), len(seeds))


if __name__ == "__main__":
    check()
