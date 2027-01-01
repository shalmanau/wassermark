"""Count exact independent edit sets under same-family spacing constraints.

This diagnostic neither changes baseline thresholds nor serves the writer.
The active state contains future vertices blocked by earlier selected edits.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import math
import sys
from statistics import median, mean
from bisect import bisect_left

from wassermark import meaning_forms
from wassermark.meaning_native import _span_key, prepare, safe_bank
from wassermark.meaning_text import Edit, _pieces, _Profile, SEED, WIDTH
from wassermark.meaning_syntax import parse_session
from wassermark.meaning_boundary import bound, columns
from .baselines import dataset

DISTANCES = {
    "forms-year-case": 500,
    "forms-goal": 1200,
    "forms-analytical": 640,
    "forms-century": 420,
    "forms-superlative": 120,
    "forms-alternative": 1250,
    "forms-cycle": 520,
    "forms-elliptic": 650,
    "forms-sequence": 710,
    "forms-more": 950,
    "forms-example": 1100,
    "forms-effect": 1900,
}


def count(choices, conflicts):
    """Count independent sets on intervals plus an arbitrary edge set."""
    order = sorted(range(len(choices)), key=lambda i: choices[i].start)
    starts = [choices[i].start for i in order]
    index = {p: i for i, p in enumerate(order)}
    margins = [0] * len(order)
    for a, b in conflicts:
        x, y = sorted((index[a], index[b]))
        if x == y:
            raise ValueError("self-loop")
        margins[x] |= 1 << y
    # Forward transfer. Expired vertices are removed from the key.
    states = [Counter() for _ in range(len(order) + 1)]
    states[0][0] = 1
    for i, k in enumerate(order):
        stop = bisect_left(starts, choices[k].end)
        active = states[i]
        for mask, n in active.items():
            states[i + 1][mask & (-1 << (i + 1))] += n
            if (mask >> i) & 1:
                continue
            forbidden = (mask | margins[i]) & (-1 << stop)
            states[stop][forbidden] += n
        active.clear()
    return states[-1][0]


def mark(text, variants, all_forms):
    """Track composites whenever they visibly include the affected wording."""
    labels = []
    for e in variants:
        tags = set()
        if e.kind in DISTANCES:
            tags.add((e.start, e.kind))
        if e.kind in ("inside", "adjacent"):
            for f in all_forms:
                if e.start <= f.start < f.end <= e.end and f.text.lower() in e.text.lower():
                    tags.add((f.start, f.kind))
        labels.append(tags)
    return labels


def edges(labels):
    out = []
    for i, first in enumerate(labels):
        for j in range(i + 1, len(labels)):
            if any(k == h and 0 < abs(a - b) < DISTANCES[k] for a, k in first for b, h in labels[j]):
                out.append((i, j))
    return out


def run(folder, inp, base, out):
    log = Counter()
    stats = []
    for d, text in dataset(inp):
        cache = json.loads((base / (d + ".json")).read_text())
        before = [Edit(**x) for x in cache["bank"]]
        known = {_span_key(text, e) for e in before}
        with parse_session():
            candidates = [e for e in meaning_forms._variants(text, folder) if e.kind in DISTANCES]
            variants = safe_bank(text, prepare(text, candidates, compose=False))
        extra = [e for e in variants if _span_key(text, e) not in known]
        after = before + extra
        opts, edits = columns(_Profile(_pieces(text), False, SEED), after, WIDTH)
        labels = mark(text, edits, variants)
        links = edges(labels)
        a, b = bound(text, before), bound(text, after)
        c = math.log2(count(opts, links))
        assert abs(b - math.log2(count(opts, ()))) < 1e-8
        log.update(e.kind for e in extra)
        record = dict(
            doc=d, extra=len(extra), edges=len(links), before=a, after=b, constrained=c, delta=c - a
        )
        stats.append(record)
        print(d, len(extra), len(links), round(b - a, 2), round(c - a, 2), flush=True)
    print("summary", median(r["delta"] for r in stats), mean(r["delta"] for r in stats), log)
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
