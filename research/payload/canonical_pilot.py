"""Re-run the published S1-live trial stream with canonical word encoding."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from wassermark import live_mark as app
from . import live
from .canonical_data import N, COUNT, pilot, prepare, save, sha


def retype(items):
    plain = [app.canonical_item(s) for s in items]
    lines = [f"{i+1})  " + ",  ".join(s.upper().split()) + "  2030."
             for i, s in enumerate(plain)]
    changed = app.parse_lines("\n".join(lines))
    if [app.canonical_item(s) for s in changed] != plain:
        raise ArithmeticError("retyping did not preserve the same words")
    return changed


def repeat(corpus, cache):
    texts, info = pilot(corpus)
    encoder, manifest = prepare(texts, info, cache / "pilot")
    if manifest != json.loads((cache / "pilot" / "manifest.json").read_text()):
        raise ValueError("pilot cache changed")
    t, w = time.process_time(), time.perf_counter()
    masks, _, swaps = live.edits()
    total = {label: Counter() for label in live.LABELS}
    timing = {"mark_ms": [], "detect_ms": []}
    by_seed = {}
    checks = Counter()

    def factory(encoding, book):
        return app.ListChannel(encoding, book, words_only=True)

    for seed in live.SEEDS:
        stats = {label: Counter() for label in live.LABELS}
        for i in range(COUNT):
            subset = live.trial(texts, encoder, i, seed, masks, swaps, timing, factory=factory)
            for label in live.LABELS:
                stats[label].update(subset[label])
            checks["retyped"] += 1
            r = np.random.default_rng([38117, seed, i])
            base = r.permutation(N)
            r.permutation(N)
            channel = factory(encoder, r.standard_normal((app.COUNT, 6, 384)))
            try:
                output, _ = channel.mark(texts["en"][i, base].tolist(), 0)
            except app.MarkError:
                checks["retype_refusals"] += 1
            else:
                items = app.parse_lines(output)
                original, changed = channel.detect(items), channel.detect(retype(items))
                if original != changed or not original["detected"] or original["number"] != 0:
                    raise ArithmeticError("canonical retyping changed detection")
                checks["retype_ok"] += 1
            if (i + 1) % 21 == 0:
                print(seed, i+1, "of", COUNT, round(time.process_time()-t, 2), "CPU s", flush=True)
        by_seed[seed] = {label: live.summary(s) for label, s in stats.items()}
        for label in live.LABELS:
            total[label].update(stats[label])
    rates = {label: live.summary(s) for label, s in total.items()}
    for row in rates.values():
        assert row["n"] == COUNT * len(live.SEEDS) * app.COUNT
        assert row["correct"] + row["ambiguous"] + row["wrong"] == row["detections"]
    criteria = dict(clean=rates["en"]["correct"] == rates["en"]["n"]-rates["en"]["refusals"],
                    de=rates["de"]["joint"] >= .65, lost=rates["de_delete"]["joint"] >= .20,
                    fpr=max(rates[k]["fpr"] for k in ("de", "de_delete")) <= .02,
                    retype=checks["retype_ok"] + checks["retype_refusals"] == checks["retyped"])
    return dict(app_sha256=sha(Path(app.__file__)), inputs=manifest,
                book=app.COUNT, alpha=app.ALPHA, per_seed=by_seed, summary=rates,
                retyping=dict(checks), criteria=criteria, passed=all(criteria.values()),
                cpu_s=time.process_time()-t, wall_s=time.perf_counter()-w,
                timing={k: dict(median=float(np.median(v)), p95=float(np.quantile(v, .95)))
                        for k, v in timing.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = repeat(args.corpus, args.cache)
    save(args.output, result)
    print("S1c Multi30K", result["criteria"], result["retyping"])
    for condition, row in result["summary"].items():
        print(condition, row["correct"], row["n"], row["null_alarms"], row["refusals"])
    if not result["passed"]:
        raise SystemExit(1)
