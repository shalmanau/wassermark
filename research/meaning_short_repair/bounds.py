"""Optimistic per-document Hamming bound for a single robust answer."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from fractions import Fraction
from math import log2, prod
from pathlib import Path

from .bench import FAMILIES
from .sources import sources
from wassermark import meaning_text as old

CLASSES = (59, 256, 1765)


def count(intervals):
    ends = []
    ways = [1]
    for start, end in sorted(intervals, key=lambda x: x[1]):
        ways.append(ways[-1]+ways[bisect_right(ends, start)])
        ends.append(end)
    return ways[-1]


def cardinalities(doc):
    p = old._pieces(doc.text)
    profile = old._Profile(p, True, old.SEED)
    by_group = defaultdict(set)
    for edit in doc.edits:
        if (result := profile.delta(edit)) is not None:
            start, end, _ = result
            assert p.groups[start] == p.groups[end-1]
            by_group[p.groups[start]].add((start, end, edit.text))
    return [count([(a,b) for a,b,_ in by_group[i]]) for i in range(p.n)]


def leftover(n):
    return Fraction(1, 1 << old.CHECK) - Fraction(1+old.MASK*n, 1 << old.check_width(n, True))


def summarize(doc):
    m = cardinalities(doc)
    n = len(m)
    total = prod(m)
    volume = 1+sum(v-1 for v in m)
    ratio = Fraction(total, volume)
    bounds = [(Fraction(prod(min(x, q) for x in m), 1+n*(q-1)), q) for q in (2,4,8,16,32,64)]
    uniform, size = max(bounds)
    assert uniform <= ratio
    alpha = Fraction(1, 1 << old.CHECK)
    stats = dict(family=doc.family, doc=doc.label, n=n, active=sum(x>1 for x in m),
                 capacity=round(log2(total), 6), volume=volume, net=round(log2(total)-log2(volume)-11, 6),
                 uniform=size, forms=" ".join(map(str, m)))
    for scope, limit in (("protected", ratio*alpha), ("remaining", ratio*leftover(n)),
                         ("equal", uniform*alpha), ("study", ratio/128)):
        for mass in CLASSES:
            stats[f"{scope}_{mass}"] = round(float(min(1,limit/mass)), 10)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [summarize(d) for d in sources(args.root, (*FAMILIES, "bank3"))]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["family"] == "bank3" and r["n"] < 64:
            print(r["doc"], r["capacity"], r["volume"], r["protected_59"], r["remaining_59"],
                  r["protected_1765"], r["equal_59"], r["forms"])


if __name__ == "__main__":
    main()
