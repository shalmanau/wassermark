"""S4d: physical item losses with blind length and width at test time."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import factorial
from pathlib import Path
from time import process_time_ns

import numpy as np
from scipy.special import log_ndtr, ndtri

from research.payload.live import inputs
from wassermark import payload as s1
from wassermark import wide_list as w
from .axis_pilot import ranker
from .pilot import HERE, ALPHAS, KEYS, count_hit, render, summarize_cpu, targets
from .reserve_vectors import load_items, Frozen

SPEC = ((12, 8), (14, 16), (20, 16), (24, 16), (24, 8))


def choices(n, j):
    return np.random.default_rng([541121, n, j]).choice(
        n, 2 if n >= 20 else 1, replace=False
    ).tolist()


def sample(rows, n, j):
    return {lang: arr[n*j:n*(j+1)] for lang, arr in rows.items()}


def modified(rows, order, missing, changed):
    altered = list(rows["en"])
    for i in changed:
        altered[i] = rows["alt"][i] if "alt" in rows else rows["de"][(i+1) % len(order)]
    return [altered[i] for i in order if i not in missing]


def read(c, hit, number, bits, m, null=False, *, new_rule=True):
    count_hit(c, hit, number, bits, null)
    # Compare with the larger pre-amendment cost of every corrected long label.
    old_p = hit.p
    if new_rule and hit.mode == "corrected" and hit.guess_bits == 16:
        old_p = w._masses(m)[-1] / factorial(m)
    good = not null and (hit.guess_value, hit.guess_bits) == (number, bits)
    for alpha, suffix in ALPHAS:
        accepted = old_p <= alpha and hit.guess_bits is not None
        c["original_correct_" + suffix] += int(accepted and good)
        c["original_wrong_" + suffix] += int(accepted and not good)


def direct(items, n, bits, seed):
    channel = w.WideList(seed)
    counters = defaultdict(Counter)
    times = defaultdict(list)
    for j, number in enumerate(targets(n, bits, len(items["en"]) // n)):
        rows = sample(items, n, j)
        index = {x: i for i, x in enumerate(rows["en"])}
        shown = channel.encode(rows["en"], number, bits)
        order = [index[x] for x in shown]
        affected = choices(n, j)
        samples = {
            "clean": shown,
            "delete": modified(rows, order, affected, []),
            "replace": modified(rows, order, [], affected),
            "null": modified(rows, list(range(n)), affected, []),
        }
        if len(affected) == 2:
            samples["mixed"] = modified(rows, order, affected[:1], affected[1:])
        for cond, texts in samples.items():
            start = process_time_ns()
            hit = channel.decode_edits(texts)
            times[cond].append(process_time_ns() - start)
            read(counters[cond], hit, number, bits, len(texts), cond == "null")
            if cond != "null" and hit.mode != "ambiguous":
                if not hit.detected or (hit.value, hit.bits) != (number, bits):
                    raise ArithmeticError("wrong or unreported message in the correction channel")
    print("direct", n, bits, seed, counters["delete"]["correct_1"],
          "out of", counters["delete"]["trials"], flush=True)
    return dict(n=n, bits=bits, key=seed, counts=render(counters), cpu=summarize_cpu(times))


def gaussian(rows, model, missing, number, changed, counter):
    # S1 iid-template benchmark. Average analytically across competitors.
    n = len(rows["en"])
    count = w._size(n)
    g = np.random.default_rng([541033, 2027, n, w._label(number, 8, n)]).standard_normal((6, 384))
    x = s1.vectors(np.stack([model.encode(x) for x in rows["en"]]))
    counter["trials"] += 1
    if x is None:
        counter["abstain_rank"] += 1
        return
    order = [i for i in s1.place(x, g) if i not in missing]
    y = s1.vectors(np.stack([model.encode(rows[changed][i]) for i in order]))
    if y is None:
        counter["abstain_rank"] += 1
        return
    z = float(s1.probes(y, g[None])[0])
    forced = float(np.exp((count - 1) * log_ndtr(z)))
    counter["forced_correct"] += forced
    for alpha, suffix in ALPHAS:
        cutoff = -ndtri(-np.expm1(np.log1p(-alpha) / count))
        correct = forced if z >= cutoff else 0.
        wrong = float(-np.expm1((count - 1) * log_ndtr(max(z, cutoff))))
        counter["correct_" + suffix] += correct
        counter["wrong_" + suffix] += wrong
        counter["abstain_" + suffix] += 1 - correct - wrong


def transfer(items, model):
    n, bits, seed = 24, 8, 2027
    g = json.loads((HERE / "axes.json").read_text())["de"]["axis"]
    channel = w.WideList(seed, ranker(model, g))
    counters = defaultdict(Counter)
    times = defaultdict(list)
    for j, number in enumerate(targets(n, bits, len(items["en"]) // n)):
        rows = sample(items, n, j)
        index = {x: i for i, x in enumerate(rows["en"])}
        order = [index[x] for x in channel.encode(rows["en"], number, bits)]
        affected = choices(n, j)
        for cond in ("de", "alt", "null"):
            if cond == "alt" and cond not in rows:
                continue
            null = cond == "null"
            ids = range(n) if null else order
            texts = [rows["de" if null else cond][i] for i in ids if i not in affected]
            for name, decode in (("expanded", channel.decode_edits), ("plain", channel.decode)):
                start = process_time_ns()
                hit = decode(texts)
                times[name+"_"+cond].append(process_time_ns() - start)
                read(counters[name+"_"+cond], hit, number, bits, len(texts), null,
                     new_rule=name == "expanded")
            if not null:
                gaussian(rows, model, affected, number, cond, counters["S1_"+cond])
    print("transfer", dict(counters["expanded_de"]), flush=True)
    return dict(n=n, bits=bits, key=seed, counts=render(counters), cpu=summarize_cpu(times))


def gate(data):
    main = [x for x in data["direct"] if x["key"] == 2027]
    ok = len(main) == len(SPEC)
    for row in main:
        c = row["counts"]["delete"]
        ok &= c["correct_1"] >= .95*c["trials"] and row["cpu"]["delete"]["median_ms"] < 100
    c = data["transfer"]["counts"]["expanded_de"]
    soft = c["correct_1"] >= .25*c["trials"] and c["wrong_1"] <= .05*c["trials"]
    return bool(ok), bool(soft)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=("pilot", "reserve"))
    parser.add_argument("source", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    if args.sample == "pilot":
        items, model = inputs(args.source, args.cache)
        items = {lang: a.ravel().tolist() for lang, a in items.items()}
        seeds = KEYS
        hard, soft = True, True
    else:
        hard, soft = gate(json.loads((HERE / "drops_pilot.json").read_text()))
        if not (hard or soft):
            raise RuntimeError("no preregistered gate passed")
        items = load_items(args.source)
        model = Frozen(items, args.cache) if soft else None
        seeds = (2027,)
    record = {}
    if hard:
        record["direct"] = [direct(items, n, bits, seed)
                            for n, bits in SPEC for seed in seeds]
    if soft:
        record["transfer"] = transfer(items, model)
    if args.sample == "pilot":
        record["passed"] = gate(record)
    file = HERE / f"drops_{args.sample}.json"
    file.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
