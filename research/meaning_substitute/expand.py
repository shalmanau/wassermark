"""Corpus-only expansion. No development data or article-specific thresholds."""

from __future__ import annotations

import argparse
import gzip
from functools import lru_cache
import json
from pathlib import Path
import random

import pymorphy3
from .material import edges, digest


def additional(graph, spans, profile, base):
    forms, uni, bi = profile
    idx = {t: i for i, t in enumerate(forms)}
    m = pymorphy3.MorphAnalyzer()

    @lru_cache(maxsize=40000)
    def lemma(x):
        return m.parse(x)[0].normal_form.replace("ё", "е")

    def freq(s):
        ids = [idx.get(t, 0) for t in s.split()]
        return (
            uni[ids[0]]
            if len(ids) == 1
            else min(bi[i].get(str(j), 0) for i, j in zip(ids, ids[1:]))
        )

    used = set(base)

    def weight(a, b, x, y, h):
        ca, cb = freq(a), freq(b)
        return (
            max(ca, cb) ** 0.33
            * min(ca, cb) ** 0.15
            * (x + y) ** 0.5
            * (1 + min(x, y)) ** 0.3
        ) * (h / (x + y) + 0.3)

    lex = []
    for r in graph:
        a, b = r["a"], r["b"]
        k = ("L", a, b)
        if k not in used and r["shared"] + r["syn"] >= 1:
            w = weight(a, b, r["x"], r["y"], r["high"]) * (
                1 + 0.5 * r["shared"] + 0.2 * r["syn"]
            )
            if w:
                lex.append((w, k))
    extra = [k for w, k in sorted(lex, reverse=True)[:1100]]
    used.update(extra)
    other = []
    for a, b, x, y, h, q in spans:
        phr = " " in a or " " in b
        if not phr and ("L", *sorted((lemma(a), lemma(b)))) in used:
            continue
        if ("P", a, b) in used or h < 2 or x + y < 8 or q < 0.65 or min(x, y) < 1:
            continue
        if len(a) < 2 or len(b) < 2 or min(freq(a), freq(b)) < 20:
            continue
        other.append((weight(a, b, x, y, h), ("P", a, b), phr))
    for multi in (False, True):
        extra.extend(
            k
            for w, k in sorted(
                ((w, k) for w, k, t in other if t == multi), reverse=True
            )[:650]
        )
    random.Random(15402).shuffle(extra)
    return extra


def main():
    cli = argparse.ArgumentParser()
    for arg in ("graph", "spans", "profile"):
        cli.add_argument(arg, type=Path)
    opt = cli.parse_args()
    graph, spans = (
        json.loads(opt.graph.read_bytes()),
        json.loads(opt.spans.read_bytes()),
    )
    with gzip.open(opt.profile, "rt") as f:
        profile = json.load(f)
    extra = additional(graph, spans, profile, edges(graph, spans))
    print(len(extra), digest(extra))
    for k in range(0, len(extra), 10):
        print(f"{k:04} " + " | ".join(f"{a}~{b}" for _, a, b in extra[k : k + 10]))


if __name__ == "__main__":
    main()
