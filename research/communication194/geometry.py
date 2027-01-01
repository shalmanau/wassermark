"""Measure reachable *local* alphabets on a frozen edit bank before coding."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from math import log2
from pathlib import Path
from statistics import median

from wassermark.meaning_boundary import columns
from wassermark.meaning_text import Edit, SEED, _Profile, _pieces
from wassermark.meaning_native import prepare, safe_bank
from wassermark.meaning_select import capacity


def records(source: Path, cache: Path):
    for line in source.read_text().splitlines():
        item = json.loads(line)
        text = item["text"]
        raw = json.loads((cache / (item["id"] + ".bank")).read_text())
        bank = prepare(text, (Edit(**e) for group in raw.values() for e in group))
        yield item, safe_bank(text, bank)


class Links(_Profile):
    def __init__(self, p):
        super().__init__(p, True, SEED + b"/s194/probe")

    def _links(self, left, seq, right):
        self.protected = False
        ret = super()._links(left, seq, right)
        self.protected = True
        return ret

    def _symbol(self, i, v):
        return v


def group_data(text, bank, width=16):
    p = _pieces(text)
    pr = Links(p)
    rows, _ = columns(pr, bank, width)
    groups = defaultdict(list)
    for c in rows:
        groups[p.groups[c.start // 2]].append(c)
    return p.n, rows, groups


def sizes(groups, b):
    values = []
    for group in groups.values():
        ordered = sorted(group, key=lambda x: x.end)
        history = [{0}]
        ends = []
        for c in ordered:
            delta = c.delta & ((1 << b) - 1)
            previous = history[bisect_right(ends, c.start)]
            history.append(history[-1] | {x ^ delta for x in previous})
            ends.append(c.end)
        values.append(len(history[-1]))
    return values


def measure(text, bank):
    n, rows, groups = group_data(text, bank)
    out = dict(groups=n, cap=round(capacity(rows), 3), active=len(groups))
    for b in range(2, 10):
        sizes_b = sizes(groups, b)
        c = round(sum(map(log2, sizes_b)), 3)
        r = b + max(b, (n - 1).bit_length())
        out[f"P{b}"] = round(c - r, 3)
        if b in [6, 7, 8]:
            out[f"M{b}"] = round(c - 2 * b, 3)
            out[f"binary{b}"] = sizes_b.count(2)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("source", "cache", "out"):
        p.add_argument(a, type=Path)
    args = p.parse_args()
    data = {
        r["id"]: measure(r["text"], bank)
        for r, bank in records(args.source, args.cache)
    }
    report = {
        k: dict(
            median=round(median(v[k] for v in data.values()), 2),
            at_least_32=sum(v[k] >= 32 for v in data.values()),
            at_least_42=sum(v[k] >= 42 for v in data.values()),
        )
        for k in next(iter(data.values()))
    }
    print(json.dumps(report, indent=2))
    args.out.write_text(
        json.dumps(dict(summary=report, documents=data), indent=2) + "\n"
    )
