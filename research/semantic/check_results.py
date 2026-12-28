"""Validate the complete H1b report against its corpus and independent H1c run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare import load, norm
from wassermark.evaluation import rate


METHODS = {"whiten", "raw", "trend", "assign", "first", "optimal", "field"}
TESTABLE = {"whiten", "raw", "trend", "assign", "field"}
CASES = {
    "multi30k": {"en", "de", "fr", "alt", "drop_en", "drop_de", "shuffle"},
    "paws": {"en", "para", "drop_en", "drop_para", "shuffle"},
}
CUTS = {"multi30k": 16_000, "paws": 12_000}


def verify_inputs(dataset, data, manifest):
    records = load(data, dataset)
    assert len(records) == manifest["n"]
    assert hashlib.sha256(json.dumps(records, ensure_ascii=False).encode()).hexdigest() == manifest["inputs_sha256"]
    ids, texts = set(), set()
    for source, variants in records:
        assert source not in ids
        ids.add(source)
        for text in variants.values():
            cleaned = norm(text)
            assert cleaned and cleaned not in texts
            texts.add(cleaned)
    if dataset == "multi30k":
        for source, variants in load(data, "pilot"):
            assert source not in ids
            assert not any(norm(text) in texts for text in variants.values())


def expected_keys(dataset):
    for n in (8, 12, 16):
        for seed in (2027, 2039, 2053):
            for condition in CASES[dataset]:
                for alpha in (0.01, 0.001):
                    for method in METHODS:
                        key = (n, seed, condition, alpha, method)
                        if method in TESTABLE:
                            yield key + ("naive" if method == "raw" else "analytic",)
                        if 1 / (CUTS[dataset] // n + 1) <= alpha:
                            yield key + ("empirical",)
                            if condition in ("de", "fr", "alt", "para"):
                                yield key + ("frozen_en",)


def verify(dataset, data, results):
    summary = json.loads((results / f"{dataset}.json").read_text())
    verify_inputs(dataset, data, summary["input"])
    with (results / f"{dataset}.csv").open() as f:
        rows = list(csv.DictReader(f))
    lookup = {
        (int(r["n"]), int(r["seed"]), r["condition"], float(r["alpha"]), r["method"], r["policy"]): r
        for r in rows
    }
    assert len(lookup) == len(rows)
    assert lookup.keys() == set(expected_keys(dataset))
    max_auc_field = 0.0
    for (n, seed, cond, alpha, method, policy), row in lookup.items():
        assert row["dataset"] == dataset and summary["cut"] == CUTS[dataset]
        ntest = (summary["input"]["n"] - summary["cut"]) // n
        assert int(row["n_test"]) == summary["sizes"][str(n)]["test"] == ntest
        ncal = CUTS[dataset] // n if policy in ("empirical", "frozen_en") else 0
        assert int(row["ncal"]) == ncal and bool(row["threshold_gt"]) == bool(ncal)
        assert int(row["n_observed"]) == (n * 3 // 4 if cond.startswith("drop") else n)
        assert 0 <= float(row["auc"]) <= 1
        for prefix in ("tp", "fp"):
            k = int(row[prefix])
            current = rate(k, ntest)
            for suffix, key in (("r", "estimate"), ("r_lo", "lo"), ("r_hi", "hi")):
                assert abs(float(row[prefix + suffix]) - current[key]) < 1e-9
            if prefix == "fp":
                assert abs(float(row["fpr_upper95_one_sided"]) - current["upper_one_sided"]) < 1e-9
            if alpha == 0.001:
                loose = lookup[n, seed, cond, 0.01, method, policy]
                assert k <= int(loose[prefix])
        if policy == "frozen_en":
            base = lookup[n, seed, "en", alpha, method, "empirical"]
            assert row["threshold_gt"] == base["threshold_gt"]
        if method == "field":
            assert row["tp"] == row["fp"]
            diff = abs(float(row["auc"]) - 0.5)
            # Tiny floating-point reorderings may resolve ties between
            # identical aggregates. Only the matched pairs can be affected.
            assert diff <= 0.5 / ntest + 1e-9
            max_auc_field = max(max_auc_field, diff)
    synchronized = 0
    if dataset == "multi30k":
        extra = json.loads((results / "geometry_multi30k.json").read_text())
        ref = extra["power"]["results"]["1"]
        for cond in ("en", "de", "drop_de"):
            for alpha in (0.01, 0.001):
                row = lookup[12, 2027, cond, alpha, "whiten", "analytic"]
                for name in ("tp", "fp"):
                    assert int(row[name]) == ref[cond][str(alpha)][name + "r"]["k"]
                    synchronized += 1
    print(dataset, len(rows), "rows checked,", synchronized, "independent H1c counts matched,",
          "max SemField AUC rounding deviation", max_auc_field)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("datasets", choices=list(CUTS), nargs="+")
    args = parser.parse_args()
    for dataset in args.datasets:
        verify(dataset, args.data, args.results)
