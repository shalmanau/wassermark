"""H4.5e diagnostic. Remove selected blank English items after all decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .cards_eval import (
    ALPHAS, MODELS, SEEDS, Mark, check, choose, edits, key_for_method, load_outputs, load_views,
    views_for,
)

METHODS = ("gaps", "h1", "h5", "dispersion")


def inspect(views, blank, seed, method, baseline):
    key = key_for_method(seed, method)
    keep, shuffle = edits(10)
    original = Mark(np.zeros(12, dtype=int), np.arange(12))
    records = {}
    for i, en in enumerate(views["en"]):
        chosen = choose(en, key, method)
        for flag, mark in (("tp", chosen), ("fp", original)):
            data = views_for(views, i, mark, keep, shuffle)
            missing = views_for({k: blank for k in views}, i, mark, keep, shuffle)
            for label, obs in data.items():
                mask = missing[label]
                assert mask.shape == (len(obs),)
                filtered = obs[~mask]
                before = check(obs, key, method)[0]
                after = check(filtered, key, method)[0] if len(filtered) >= 2 else 1.0
                if not mask.any() and before != after:
                    raise AssertionError("an unaffected score changed")
                records.setdefault(label, {}).setdefault(flag, []).append(
                    (before, after, int(mask.sum()))
                )
    report = {}
    for condition, experiment in records.items():
        by_flag = {}
        for flag, result in experiment.items():
            previous, filtered, removed = np.asarray(result).T
            entry = {
                "removed": int(removed.sum()),
                "affected_lists": int(np.count_nonzero(removed)),
            }
            for alpha in ALPHAS:
                before, after = previous <= alpha, filtered <= alpha
                if before.sum() != baseline[condition][str(alpha)][flag]:
                    raise ArithmeticError("H4.5 counts did not reproduce")
                entry[str(alpha)] = {
                    "original": int(before.sum()), "filtered": int(after.sum()),
                    "lost": int((before & ~after).sum()), "gained": int((~before & after).sum()),
                }
            by_flag[flag] = entry
        report[condition] = by_flag
    return {"seed": seed, "method": method, "conditions": report}


def run(root, report):
    earlier = json.loads(report.read_text())
    if earlier["device"] != "cuda":
        raise ValueError("the primary GPU run is required")
    sources = load_outputs(root)
    result = {}
    for model in MODELS:
        views = load_views(root / (model + "-completion.npz"))
        prior = earlier["models"][model]["views"]["completion"]
        hashes = {k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in views.items()}
        if prior["inputs_sha256"] != hashes:
            raise ValueError("different embedding cache")
        base = {(r["seed"], r["method"]): r["conditions"] for r in prior["by_seed"]}
        blank = np.array([not s["completion"].strip() for s in sources[model]]).reshape(10, 12, 4)
        checks = [inspect(views, blank, s, m, base[s, m]) for s in SEEDS for m in METHODS]
        if model == "mdlm" and blank.any():
            raise ArithmeticError("MDLM unexpectedly has blank items")
        primary = checks[0]["conditions"]
        found = [primary[k]["tp"]["0.01"]["filtered"] for k in ("en", "de_drop", "shuffle")]
        result[model] = {
            "blank": int(blank.sum()), "primary_counts": found,
            "original_detection_gate_still_passes": found[0] >= 9 and found[1] >= 6 and found[2] <= 2,
            "lost_two_in_primary": primary["de_drop"]["tp"]["0.01"]["lost"] >= 2,
            "by_seed": checks,
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = run(args.root, args.report)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
