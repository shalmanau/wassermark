"""Frozen S4 pilot on the old Multi30K validation cache, with public methods."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from time import process_time_ns

import numpy as np
from scipy.special import log_ndtr, ndtri

from research.payload.live import inputs
from wassermark import payload as s1
from wassermark import wide_list as w
from wassermark.minilm import MiniLM

HERE = Path(__file__).parent
KEYS = (2027, 2039, 2053)
SCENARIOS = ((10, 8), (11, 8), (12, 8), (14, 8), (14, 16), (24, 8), (24, 16))
ALPHAS = ((.01, "1"), (.001, "01"))
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def targets(n, bits, count):
    values = np.random.default_rng([541031, n, bits]).integers(0, 1 << bits, count)
    values[:2] = [0, (1 << bits) - 1][:count]
    return values.tolist()


def replace_word(text, neighbor):
    old = list(WORD.finditer(text))
    new = WORD.findall(neighbor)
    for left, right in zip(old, new):
        if left.group().casefold() != right.casefold():
            return text[:left.start()] + right + text[left.end():]
    if old:
        token = "The" if old[0].group().casefold() != "the" else "One"
        return token + text[old[0].end():] if not old[0].start() else (
            text[:old[0].start()] + token + text[old[0].end():]
        )
    raise ValueError("the designated English source has no words")


def scenarios(items, n, j):
    begin = j * n
    block = {lang: list(arr[begin:begin+n]) for lang, arr in items.items()}
    choice = int(np.random.default_rng([541032, n, j]).integers(n))
    clean = block["en"]
    block["word"] = clean.copy()
    block["word"][choice] = replace_word(clean[choice], clean[(choice+1) % n])
    block["phrase"] = clean.copy()
    if "alt" in block:
        block["phrase"][choice] = block["alt"][choice]
    else:
        # Completely replace an item by the German translation of a donor.
        block["phrase"][choice] = block["de"][(choice+1) % n]
    return block


class Lookup:
    def __init__(self, base, onnx):
        self.base = base
        self.onnx = onnx

    @lru_cache(maxsize=4096)
    def encode(self, text):
        if self.base is not None and text in self.base.items:
            return self.base.encode(text)
        return self.onnx.encode(text)


def summarize_cpu(times):
    return {k: {"n": len(v), "median_ms": float(np.median(v))*1e-6,
                "p95_ms": float(np.quantile(v, .95))*1e-6}
            for k, v in times.items() if v}


def count_hit(c, hit, number, bits, is_null):
    c["trials"] += 1
    c["mode_" + hit.mode] += 1
    available = hit.guess_bits is not None
    good = available and not is_null and (hit.guess_value, hit.guess_bits) == (number, bits)
    c["forced_correct"] += int(good)
    c["forced_wrong"] += int(available and not good)
    c["ambiguous"] += int(hit.mode == "ambiguous")
    for alpha, suffix in ALPHAS:
        accepted = available and hit.p <= alpha
        c["correct_" + suffix] += int(accepted and good)
        c["wrong_" + suffix] += int(accepted and not good)
        c["wrong_bits_" + suffix] += int(accepted and hit.guess_bits != bits)
        c["abstain_" + suffix] += int(not accepted)
        c["center_" + suffix] += int(accepted and good and hit.mode == "center")
        c["hard_" + suffix] += int(accepted and good and hit.mode in ("center", "corrected"))
        c["hard_wrong_" + suffix] += int(accepted and not good and hit.mode in ("center", "corrected"))


def wide_group(channel, rows, number, bits, counters, times):
    items = rows["en"]
    start = process_time_ns()
    try:
        shown = channel.encode(items, number, bits)
    except ValueError:
        if len(set(map(w.canonical, items))) == len(items):
            raise
        for cond in rows:
            c = counters[cond]
            c["trials"] += 1
            c["write_failure"] += 1
            for _, suffix in ALPHAS:
                c["abstain_" + suffix] += 1
        shown = None
    times["encode"].append(process_time_ns() - start)
    if shown is not None:
        if Counter(shown) != Counter(items):
            raise ArithmeticError("the writer changed a source")
        pos = {txt: i for i, txt in enumerate(items)}
        order = [pos[line] for line in shown]
        samples = {k: [lst[i] for i in order] for k, lst in rows.items()}
    else:
        samples = {}
    samples["null"] = items
    for cond, sample in samples.items():
        start = process_time_ns()
        hit = channel.decode(sample)
        times["decode_" + cond].append(process_time_ns() - start)
        count_hit(counters[cond], hit, number, bits, cond == "null")
        if cond in ("en", "phrase", "word"):
            if not hit.detected or hit.value != number or hit.bits != bits:
                raise ArithmeticError("single-item guarantee failed")
            if len(items) >= 11 and not (len(items) == 13 and bits == 16) and hit.p > .001:
                raise ArithmeticError("single-item p-value failed")


def s1_group(lookup, seed, rows, number, bits, counters):
    n = len(rows["en"])
    m = w._size(n)
    label = w._label(number, bits, n)
    g = np.random.default_rng([541033, seed, n, label]).standard_normal((6, 384))
    views = {k: s1.vectors(np.array([lookup.encode(x) for x in texts]))
             for k, texts in rows.items()}
    order = None if views["en"] is None else s1.place(views["en"], g)
    for cond, x in views.items():
        c = counters[cond]
        c["trials"] += 1
        if x is None or order is None:
            c["abstain_rank"] += 1
            continue
        z = float(s1.probes(x[order], g[None])[0])
        forced = float(np.exp((m - 1) * log_ndtr(z)))
        c["forced_correct"] += forced
        for alpha, suffix in ALPHAS:
            cutoff = -ndtri(-np.expm1(np.log1p(-alpha) / m))
            correct = forced if z >= cutoff else 0.
            wrong = float(-np.expm1((m - 1) * log_ndtr(max(z, cutoff))))
            c["correct_" + suffix] += correct
            c["wrong_" + suffix] += wrong
            c["abstain_" + suffix] += 1 - correct - wrong


def render(counters):
    return {cond: dict(c) for cond, c in counters.items()}


def evaluate(items, lookup, specs=SCENARIOS, ranks=("lexical", "semantic", "s1")):
    out = []
    for n, bits in specs:
        count = len(items["en"]) // n
        numbers = targets(n, bits, count)
        blocks = [scenarios(items, n, j) for j in range(count)]
        for seed in KEYS:
            for rank in ranks:
                times = defaultdict(list)
                counters = defaultdict(Counter)
                ranker = w.semantic_ranker(lookup, seed) if rank == "semantic" else None
                channel = w.WideList(seed, ranker)
                for rows, number in zip(blocks, numbers, strict=True):
                    if rank == "s1":
                        s1_group(lookup, seed, rows, number, bits, counters)
                    else:
                        wide_group(channel, rows, number, bits, counters, times)
                out.append(dict(n=n, bits=bits, key=seed, method=rank,
                                counts=render(counters), cpu=summarize_cpu(times)))
        print(n, bits, count, "lists per key completed", flush=True)
    return out


def measure_uncached(onnx, items):
    data = {}
    channel = w.WideList(2027, w.semantic_ranker(onnx, 2027))
    for n, bits in [(12, 8), (14, 16), (24, 16)]:
        times = defaultdict(list)
        for j, number in enumerate(targets(n, bits, 8)):
            block = scenarios(items, n, j)
            wide_group(channel, {k: block[k] for k in ("en","word","de")},
                       number, bits, defaultdict(Counter), times)
        data[str(n)] = summarize_cpu(times)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "cache", "model"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    items, cached = inputs(args.corpus, args.cache)
    items = {lang: arr.ravel().tolist() for lang, arr in items.items()}
    onnx = MiniLM(args.model)
    lookup = Lookup(cached, onnx)
    manifest = hashlib.sha256((args.cache / "manifest.json").read_bytes()).hexdigest()
    results = evaluate(items, lookup)
    uncached = measure_uncached(onnx, items)
    record = dict(pilot_manifest_sha256=manifest, evaluation=results, uncached_cpu=uncached)
    (HERE / "pilot.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
