"""Exploratory quality-conditioned yield after the frozen H2b analysis."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from research.diffusion.sensitivity import (
    _pools, Mark, METHODS, SEEDS, ALPHAS, digest, read, audit_point, score_groups,
)
from wassermark.evaluation import paired_delta

FILTERS = ("all", "utf8", "max_six", "no_repeat", "no_repeat_stable_bpe")


def flags(rows, view):
    """Filter original completions, retaining denominators on all views."""
    ok = np.array([bool(r["en"].strip()) and bool(r[view].strip())
                   and "\ufffd" not in r["en"]+r[view] for r in rows])
    counts = np.rint(np.array([r["repeat3"] for r in rows])*30).astype(int)
    no_repeat = ok & (counts == 0)
    stable = np.array([not r["retokenized_changed"] for r in rows])
    return np.stack((np.ones_like(ok), ok, ok & (counts <= 6), no_repeat, no_repeat & stable))


def run(args):
    base = args.run
    files = [base/"report.json", base/"transformed.jsonl", base/"sources.json",
             args.tables or (base/"tables.npz"), args.tokenizer]
    audit = read(args.audit)
    if audit["verified_cells"] != 120 or any(
        audit["inputs_sha256"][p.name] != digest(p) for p in files
    ):
        raise ValueError("Require the prior complete sensitivity check on exactly these files")
    report = read(files[0])
    with files[1].open(encoding="utf-8") as f:
        rows = [json.loads(s) for s in f]
    ids = [r["source"] for r in read(files[2])["paired"]]
    with np.load(files[3], allow_pickle=False) as data:
        weights = dict(data)
    tok = Tokenizer.from_file(str(files[4]))
    by_key, markers = {}, defaultdict(list)
    for method in METHODS:
        for key in SEEDS:
            mark = Mark(method, key, weights, tok)
            pools = _pools(rows, method, key)
            if [r["source"] for r in pools["marked"]] != ids:
                raise ValueError("Source order mismatch")
            scores, blanks = score_groups(mark, pools)
            del mark
            for item in report["points"]:
                if item["method"] != method or item["key"] != key:
                    continue
                audit_point(item, scores, blanks)
                view, origin = item["view"], item["threshold_from"]
                threshold, alpha = item["threshold_strict_gt"], item["nominal_fpr"]
                tag = f"{method}-{key}-{view}-{origin}-{alpha}"
                entry = {}
                for pool in ("marked", "negative"):
                    accepted = flags(pools[pool], view)
                    positive = accepted & (scores[view][pool] > threshold)
                    entry[pool] = [positive.shape[1], accepted.sum(-1).tolist(), positive.sum(-1).tolist()]
                    if pool == "marked" and view == origin:
                        markers[view, alpha, method].append(positive)
                by_key[tag] = entry
    compare = {}
    for view in ("en", "de", "cut"):
        for alpha in ALPHAS:
            scores = {m: np.mean(markers[view, alpha, m], axis=0) for m in METHODS}
            stats = {}
            for i, name in enumerate(FILTERS):
                d = paired_delta(scores["h2"][i], scores["one_way"][i], ids, seed=717, draws=3000)
                stats[name] = dict(difference=d, fraction={m: float(s[i].mean()) for m, s in scores.items()})
            compare[f"{view}-{alpha}"] = stats
    if len(by_key) != 120:
        raise ValueError("Incomplete audit")
    return dict(model=audit["model"], audit_sha256=digest(args.audit),
                format=["n", "eligible_by_filter", "detected_and_eligible_by_filter"],
                order=FILTERS, results=compare, points=by_key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "tokenizer", "audit", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--tables", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new report path")
    result = run(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for tag in ("en-0.01", "de-0.01"):
        for label, item in result["results"][tag].items():
            print(tag, label, *(f"{v:.4f}" for v in item["fraction"].values()),
                  "difference", *(f"{item['difference'][k]:.4f}" for k in ("delta", "lo", "hi")))
