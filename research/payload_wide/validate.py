"""Independent, fixed-key S4 validation. Never export the input texts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from wassermark import wide_list as w
from .axis_pilot import ranker
from .pilot import HERE, KEYS, evaluate, render, s1_group, targets, wide_group
from .reserve_vectors import load_items, Frozen

DIRECT = ((10, 8), (11, 8), (12, 8), (13, 8), (13, 16), (14, 16))
TRANSFER = ((12, 8), (24, 8), (24, 16))


def interval(x, n):
    ci = binomtest(int(x), int(n)).proportion_ci(confidence_level=.95, method="exact")
    return [float(ci.low), float(ci.high)]


def annotate(out):
    data = out["counts"]["null"]
    out["null_ci95"] = {level: interval(data["wrong_" + level], data["trials"])
                        for level in ("1", "01")}


def contrast(a, b):
    a = np.asarray(a, dtype=np.int16)
    b = np.asarray(b, dtype=np.int16)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("unpaired sets")
    delta = a - b
    up, down = int((delta > 0).sum()), int((delta < 0).sum())
    p = binomtest(up, up+down, p=.5).pvalue if up + down else 1.
    rng = np.random.default_rng(541073)
    empirical = np.empty(20000)
    for begin in range(0, len(empirical), 200):
        idx = rng.integers(len(delta), size=(200, len(delta)))
        empirical[begin:begin+200] = delta[idx].mean(axis=1)
    return dict(n=len(a), effects=[up, down], p_two_sided=float(p),
                mean=float(delta.mean()), paired_ci95=np.quantile(empirical, [.025, .975]).tolist())


def rule(items, score, method, seed, n, bits):
    channel = w.WideList(seed, score)
    count = len(items["en"]) // n
    values = targets(n, bits, count)
    counters = defaultdict(Counter)
    times = defaultdict(list)
    correct = []
    for j, number in enumerate(values):
        rows = {k: v[j*n:j*n+n] for k, v in items.items()}
        before = counters["de"]["correct_1"]
        wide_group(channel, rows, number, bits, counters, times)
        correct.append(counters["de"]["correct_1"] - before)
    if set(correct) - {0, 1}:
        raise ArithmeticError("invalid row summary")
    out = dict(n=n, bits=bits, key=seed, method=method, counts=render(counters))
    annotate(out)
    return out, correct


def conditional(items, model, n, bits):
    count = len(items["en"]) // n
    counters = defaultdict(Counter)
    values = targets(n, bits, count)
    for j, number in enumerate(values):
        rows = {k: v[j*n:j*n+n] for k, v in items.items()}
        s1_group(model, 2027, rows, number, bits, counters)
    return dict(n=n, bits=bits, key=2027, method="S1", counts=render(counters))


def semantics(items, model):
    axes = json.loads((HERE / "axes.json").read_text())
    rules = [("DE", 2027, ranker(model, axes["de"]["axis"])),
             ("RU", 2027, ranker(model, axes["ru"]["axis"])),
             ("length", 2027, lambda x: sum(ch.isalpha() for ch in x))]
    rules.extend(("random", seed, w.semantic_ranker(model, seed)) for seed in KEYS)
    scores = []
    paired = []
    for n, bits in TRANSFER:
        results = {}
        for name, seed, score in rules:
            out, correct = rule(items, score, name, seed, n, bits)
            scores.append(out)
            if seed == 2027:
                results[name] = correct
            c = out["counts"]["de"]
            print(n, bits, name, seed, c["correct_1"], c["wrong_1"], flush=True)
        paired.append(dict(n=n, bits=bits, contrast=contrast(results["DE"], results["random"])))
        scores.append(conditional(items, model, n, bits))
    return dict(scores=scores, contrasts=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--phase", choices=("direct", "transfer", "both"), default="both")
    args = parser.parse_args()
    items = load_items(args.input)
    digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
    if args.phase != "transfer":
        out = evaluate(items, None, specs=DIRECT, ranks=("lexical",))
        for entry in out:
            annotate(entry)
        record = dict(input_sha256=digest, scores=out)
        (HERE / "direct.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    if args.phase != "direct":
        record = dict(input_sha256=digest, **semantics(items, Frozen(items, args.directory)))
        (HERE / "transfer.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
