"""Blind H2b scoring, with fixed-key thresholds and paired source-level CIs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from research.diffusion.controls import Mark, METHODS
from wassermark.evaluation import fixed_key_report, paired_delta

VIEWS = ("en", "de", "cut")
ALPHAS = (0.01, 0.001)


def summary(rows):
    out = {"n": len(rows)}
    for metric in ("external_nll", "kl", "base_nll", "repeat3", "retokenized_changed"):
        out[metric] = float(np.mean([r[metric] for r in rows]))
    out["ppl"] = float(np.exp(out["external_nll"]))
    out["empty"] = {view: sum(not r[view].strip() for r in rows) for view in VIEWS}
    return out


def _ids(rows):
    return [r["source"] for r in rows]


def _pools(rows, method, key):
    groups = {g: [r for r in rows if r["group"] == g] for g in ("calibration", "negative")}
    groups["clean"] = [r for r in rows if r["group"] == "paired" and r["method"] == "clean"]
    groups["marked"] = [r for r in rows if r["key"] == key and r["method"] == method]
    if _ids(groups["clean"]) != _ids(groups["marked"]):
        raise ValueError(f"Unpaired rows in {method}/{key}")
    return groups


def _evaluate(mark, pools, smoke):
    """Reuse the same unmarked scores for all tests with this fixed key."""
    records, shifts, details = [], {}, {}
    lengths = [len(v) for v in pools.values()]
    all_rows = [r for values in pools.values() for r in values]
    views = {}
    for view in VIEWS:
        start = time.perf_counter()
        values, empty = mark.score([r[view] for r in all_rows], "de" if view == "de" else "en")
        details[view] = dict(seconds=time.perf_counter()-start, n=len(all_rows), zero_features=empty)
        if not np.all(np.isfinite(values)):
            raise ValueError("Nonfinite detector score")
        views[view] = dict(zip(pools, np.split(values, np.cumsum(lengths)[:-1]), strict=True))
    if smoke:
        return records, shifts, details
    for view, z in views.items():
        sd = float(z["calibration"].std(ddof=1))
        if not sd:
            raise ValueError("Constant calibration scores")
        shifts[view] = (z["marked"] - z["clean"]) / sd
        details[view].update(
            d=float(shifts[view].mean()), sd=sd,
            clean_mean=float(z["clean"].mean()), marked_mean=float(z["marked"].mean()),
        )
        for threshold_from in ([view] if view == "en" else [view, "en"]):
            for alpha in ALPHAS:
                row = fixed_key_report(
                    views[threshold_from]["calibration"], z["negative"], z["marked"],
                    calibration_ids=_ids(pools["calibration"]), negative_ids=_ids(pools["negative"]),
                    positive_ids=_ids(pools["marked"]), alpha=alpha,
                )
                row.update(method=mark.method, key=mark.key, view=view, threshold_from=threshold_from)
                records.append(row)
    return records, shifts, details


def compare(keys, rows, effects, reports):
    result = {"quality": {}, "views": {}}
    plain = _pools(rows, "h2", keys[0])["clean"]
    ids = _ids(plain)
    result["quality"]["clean"] = summary(plain)
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        result["quality"][method] = summary(selected)
    for view in VIEWS:
        stats = {}
        for method in METHODS:
            d = np.mean([effects[method, key][view] for key in keys], axis=0)
            h2 = np.mean([effects["h2", key][view] for key in keys], axis=0)
            row = {
                "d": float(d.mean()),
                "h2_minus_method": paired_delta(h2, d, ids, seed=715, draws=3000),
                "points": [],
            }
            for origin in ([view] if view == "en" else [view, "en"]):
                for alpha in ALPHAS:
                    rr = [item for item in reports if item["view"] == view
                          and item["method"] == method and item["threshold_from"] == origin
                          and item["nominal_fpr"] == alpha]
                    if len(rr) != len(keys):
                        raise ValueError("Missing or repeated key")
                    row["points"].append(dict(
                        nominal=alpha, threshold_from=origin,
                        tpr=float(np.mean([item["tpr"]["estimate"] for item in rr])),
                        fpr=float(np.mean([item["fpr"]["estimate"] for item in rr])),
                        auc=float(np.mean([item["auroc"] for item in rr])),
                    ))
            stats[method] = row
        result["views"][view] = stats
    controls = [m for m in METHODS if m != "h2"]
    strongest = max(controls, key=lambda m: result["views"]["de"][m]["d"])
    gain = result["views"]["de"][strongest]["h2_minus_method"]
    q = result["quality"]
    result["check"] = dict(
        strongest=strongest, difference=gain,
        effect_gate=bool(gain["delta"] >= 0.50 and gain["lo"] > 0),
        kl_gate=all(abs(q[m]["kl"] - 0.12) <= 0.024 for m in METHODS),
        nll_gate=q["h2"]["external_nll"] - q["clean"]["external_nll"] <= 0.30,
        repetition_gate=q["h2"]["repeat3"] - q["clean"]["repeat3"] <= 0.05,
    )
    return result


def analyse(out, tok, tables, rows, meta):
    t0 = time.perf_counter()
    op, details, effects = [], {}, {}
    for key in meta["seed_keys"]:
        for method in METHODS:
            pools = _pools(rows, method, key)
            mark = Mark(method, key, tables, tok)
            points, effects[method, key], score_meta = _evaluate(mark, pools, meta["smoke"])
            details[f"{method}-{key}"] = {"quality": summary(pools["marked"]), "scores": score_meta}
            op.extend(points)
            del mark
    result = dict(per_key=details, points=op)
    if not meta["smoke"]:
        result["summary"] = compare(meta["seed_keys"], rows, effects, op)
        print("Primary criterion", result["summary"]["check"], flush=True)
    result["report_seconds"] = time.perf_counter() - t0
    (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--tables", type=Path)
    args = p.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    rows = [json.loads(s) for s in (args.run / "transformed.jsonl").read_text().splitlines()]
    progress = json.loads((args.run / "progress.json").read_text())
    with np.load(args.tables or (args.run / "tables.npz"), allow_pickle=False) as data:
        analyse(args.run, tok, dict(data), rows, progress)
