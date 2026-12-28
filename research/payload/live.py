"""S1-live. Exercise the exact 17-template application code with fresh test books."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
from time import process_time, process_time_ns
import unicodedata

import numpy as np

from research.semantic.prepare import load as load_texts
from research.smooth.pilot import COUNT, N, SEEDS, edits
from research.payload.pilot import EXPECTED, load, plan
from wassermark import live_mark as app


LABELS = ("en", "de", "fr", "alt", "de_delete", "de_adj", "shuffle", "de_keep8", "de_keep6")


class Cached:
    def __init__(self, items, arrays):
        self.items = {}
        for lang, x in arrays.items():
            for text, vector in zip(items[lang].ravel(), x.reshape(COUNT*N, 384), strict=True):
                key = unicodedata.normalize("NFC", text)
                if text != key:
                    raise ValueError("the cached string requires NFC conversion")
                if key in self.items:
                    raise ValueError("expected unique captions")
                self.items[key] = vector

    def encode(self, text):
        return self.items[text]


def inputs(corpus, root):
    rows = load_texts(corpus, "pilot")
    checksum = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
    if checksum != EXPECTED["inputs_sha256"]:
        raise ValueError("unexpected source IDs or captions")
    arrays = load(root)
    items = {lang: np.asarray([s[lang] for _, s in rows[:COUNT*N]], dtype=object).reshape(COUNT, N)
             for lang in arrays}
    return items, Cached(items, arrays)


def rendered(texts, numbered=False):
    if numbered:
        output = "\n".join(f"{i+1}. {line}" for i, line in enumerate(texts))
    else:
        output = app.display_lines(texts)
    items = app.parse_lines(output)
    if items != list(texts):
        raise ArithmeticError("formatting changed a caption")
    return items


def modify(texts, order, label, keep, swap, shuffle):
    if len(keep) < N:
        order = order[np.isin(order, keep)]
    if swap is not None:
        order = order[swap]
    if label == "shuffle":
        order = order[shuffle]
    return texts[order]


def count(hit, expected, null, stats):
    a = "null_" if null else ""
    if not hit["detected"]:
        return
    stats[a+"detections"] += 1
    stats[a+"exact"] += int(hit["exact"])
    stats[a+"ambiguous"] += int(hit["ambiguous"])
    if hit["ambiguous"]:
        return
    if not null:
        correct = hit["number"] == expected
        stats["correct"] += int(correct)
        stats["wrong"] += int(not correct)
        if expected is None:
            stats["service_correct"] += int(correct)
        else:
            stats["numeric_correct"] += int(correct)
        if hit["exact"]:
            stats["exact_correct"] += int(correct)
    elif hit["number"] is not None:
        stats["null_numbers"] += 1


def trial(data, encoder, i, seed, masks, swaps, timing, *, factory=app.ListChannel):
    plan_i = [r for r in plan(i, masks, swaps) if r[0] in LABELS]
    names = {s: j for j, s in enumerate(data["en"][i])}
    stats = {label: Counter() for label in LABELS}
    rng = np.random.default_rng([38117, seed, i])
    for number in [*range(16), None]:
        base = rng.permutation(N)
        shuffle = rng.permutation(N)
        book = rng.standard_normal((app.COUNT, 6, 384))
        channel = factory(encoder, book)
        input_items = rendered(data["en"][i, base], numbered=True)
        started = process_time_ns()
        try:
            sent, creation = channel.mark(input_items, number)
        except app.MarkError:
            order = None
        else:
            latency = process_time_ns() - started
            permuted = app.parse_lines(sent)
            order = np.array([names[s] for s in permuted])
            if not np.array_equal(np.sort(order), np.arange(N)):
                raise ArithmeticError("changed items")
            if creation["ambiguous"] or creation["number"] != number or not creation["exact"]:
                raise ArithmeticError("live sender issued an inconsistent claim")
            timing["mark_ms"].append(latency / 1e6)
        for label, lang, keep, swap in plan_i:
            s = stats[label]
            s["n"] += 1
            s["service_n" if number is None else "numeric_n"] += 1
            for null, ids in ((True, base), (False, order)):
                if ids is None:
                    s["refusals"] += 1
                    continue
                selected = modify(data[lang][i], ids, label, keep, swap, shuffle)
                lines = rendered(selected, numbered=not null)
                tic = process_time_ns()
                hit = channel.detect(lines)
                elapsed = (process_time_ns() - tic) / 1e6
                if label == "en" and not null:
                    timing["detect_ms"].append(elapsed)
                    if hit["number"] != number or not hit["detected"] or hit["ambiguous"]:
                        raise ArithmeticError("issued number was lost on a clean list")
                count(hit, number, null, s)
    return stats


def summary(s):
    n = s["n"]
    return dict(n=n, refusals=s["refusals"], exact=s["exact"], exact_correct=s["exact_correct"],
                ambiguous=s["ambiguous"], detections=s["detections"], correct=s["correct"],
                service_n=s["service_n"], service_correct=s["service_correct"],
                numeric_n=s["numeric_n"], numeric_correct=s["numeric_correct"], wrong=s["wrong"],
                null_alarms=s["null_detections"], null_exact=s["null_exact"],
                null_ambiguous=s["null_ambiguous"], null_numbers=s["null_numbers"],
                tpr=s["detections"]/n, joint=s["correct"]/n,
                fpr=s["null_detections"]/n,
                precision=s["correct"]/s["detections"] if s["detections"] else None)


def run(corpus, root, output):
    if app.COUNT != 17 or app.ALPHA != .01:
        raise ValueError("check the registered app revision")
    begin = process_time()
    texts, encoder = inputs(corpus, root)
    masks, _, swaps = edits()
    total = {label: Counter() for label in LABELS}
    timing = {"mark_ms": [], "detect_ms": []}
    by_seed = {}
    for seed in SEEDS:
        stats = {label: Counter() for label in LABELS}
        for i in range(COUNT):
            subset = trial(texts, encoder, i, seed, masks, swaps, timing)
            for label in LABELS:
                stats[label].update(subset[label])
            if (i+1) % 21 == 0:
                print(seed, i+1, "of", COUNT, flush=True)
        by_seed[seed] = {label: summary(counts) for label, counts in stats.items()}
        for label in LABELS:
            total[label].update(stats[label])
    rates = {label: summary(counts) for label, counts in total.items()}
    for r in rates.values():
        assert r["n"] == COUNT * len(SEEDS) * app.COUNT
        assert r["correct"] + r["ambiguous"] + r["wrong"] == r["detections"]
    criteria = dict(clean=rates["en"]["correct"] == rates["en"]["n"]-rates["en"]["refusals"],
                    de=rates["de"]["joint"] >= .65, lost=rates["de_delete"]["joint"] >= .20,
                    fpr=max(rates[k]["fpr"] for k in ("de", "de_delete")) <= .02)
    dev = Path(inspect.getsourcefile(app))
    report = dict(sha256=hashlib.sha256(dev.read_bytes()).hexdigest(), inputs=EXPECTED,
                  book=app.COUNT, alpha=app.ALPHA, per_seed=by_seed, summary=rates,
                  criteria=criteria, passed=all(criteria.values()),
                  cpu_s=process_time()-begin,
                  timing={k: dict(median=float(np.median(v)), p95=float(np.quantile(v, .95)))
                          for k, v in timing.items()})
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("S1-live", report["passed"], report["timing"])


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("corpus", type=Path)
    arg.add_argument("root", type=Path)
    arg.add_argument("output", type=Path)
    run(**vars(arg.parse_args()))
