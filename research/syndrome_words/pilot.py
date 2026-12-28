"""Measure reachable fractions on exactly the same choices, integrated over shifts."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from wassermark.word_payload import BinaryBasis, WordPayload
from wassermark.syndrome_words import SyndromeWords, WIDTHS
from wassermark.wordcode import words
from research.word_payload.pilot import CASES, SEEDS, FROZEN, source

CONFIG = [(name, mode, a) for name in ("s7", "s8") for mode,a in WIDTHS
          if name == "s8" or (mode,a) != ("two", .01)]
LENGTHS = (6, 9, 12, 16, 21)


def reader(name, mode, alpha, key):
    if name == "s8":
        return SyndromeWords(key[:38], protection=mode, alpha=alpha)
    if name != "s7":
        raise ValueError(name)
    return WordPayload(key[:37] if mode == "one" else key, protection=mode, alpha=alpha)


def sample(codec, src, fixed):
    parts = [p for s in src for p in s]
    p = codec.prepare(parts)
    a, b = BinaryBasis(), BinaryBasis()
    before = 0
    ranks = []
    for n in LENGTHS:
        end = sum(map(len, src[:n]))
        for j in range(before, end):
            a.add(p.columns[j] % (1<<codec.short), j)
            b.add(p.columns[j], j)
        before = end
        ranks.append((a.rank, b.rank))
    assert ranks[-1] == (p.rank(8), p.rank(16))
    if not fixed:
        return ranks, None
    attempts = []
    for bits, value in CASES:
        marked = p.encode(value, bits=bits)
        obs = dict(bits=bits, value=value, written=marked is not None)
        if marked is not None:
            obs.update(words=len(words(marked.text)), changed=len(marked.changed))
        attempts.append(obs)
    return ranks, attempts


def summarize(a, width):
    fraction = 2.**(a-width)
    return dict(width=width, mean_rank=float(a.mean()), full=int(sum(a == width)),
                coverage=float(fraction.mean()), hist=dict(sorted(Counter(a.tolist()).items())))


def run(out):
    src = source()
    rng = np.random.default_rng(85401)
    keys = [rng.bytes(39) for _ in range(256)]
    sizes = [dict(sentences=n, options=sum(p.first != p.other for s in src[:n] for p in s),
                  words=len(words(" ".join(p.first for s in src[:n] for p in s)))) for n in LENGTHS]
    rep = dict(sha256=FROZEN, seed=85401, keys=len(keys), sizes=sizes, comparison={})
    coverage = {}
    for config in CONFIG:
        group = rep["-".join(map(str,config))] = {}
        for seed in SEEDS:
            key = np.random.default_rng([72819, seed]).bytes(39)
            codec = reader(*config, key)
            ranks, attempts = sample(codec, src, True)
            group[str(seed)] = dict(ranks=ranks, attempts=attempts)
        group["size"] = codec.false_alarm
        dims = [codec.short, codec.long]
        raw = np.array([sample(reader(*config, k), src, False)[0] for k in keys])
        group["results"] = records = []
        for i, n in enumerate(LENGTHS):
            entry = dict(sentences=n)
            for j, b in enumerate((8, 16)):
                entry[str(b)] = summarize(raw[:, i, j], dims[j])
                coverage[config, n, b] = 2.**(raw[:, i, j]-dims[j])
            records.append(entry)
        print(config, [round(r['16']['coverage'], 4) for r in records],
              [r['16']['full'] for r in records], flush=True)
    bsr = np.random.default_rng(85402).integers(256, size=(5000,256))
    for name, mode, alpha in CONFIG:
        if name != "s7":
            continue
        a, b = ("s7",mode,alpha), ("s8",mode,alpha)
        diffs = rep["comparison"][f"{mode}-{alpha}"] = []
        for n in LENGTHS:
            row = dict(sentences=n)
            for width in (8,16):
                d = coverage[b,n,width]-coverage[a,n,width]
                row[str(width)] = dict(gain=float(np.mean(d)),
                     ci95=np.quantile(d[bsr].mean(axis=1), [.025,.975]).tolist())
            diffs.append(row)
    main = rep["comparison"]["one-0.001"]
    rep["pass"] = main[2]["16"]["gain"] >= .15 and main[4]["16"]["gain"] > -.05
    print("gate", rep["pass"], main[2]["16"], main[4]["16"], flush=True)
    out.write_text(json.dumps(rep, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
