"""Sensitivity of the clean throughput to allocating bits for presence and repair."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from random import Random
import json
from statistics import median

from research.communication194.geometry import records
from wassermark.meaning_boundary import columns
from wassermark.meaning_channel import profile
from wassermark.meaning_reviewcost import ReviewCost, surcharge
from wassermark.meaning_select import capacity, select
from wassermark.meaning_spread import LinkProfile
from wassermark.meaning_text import _pieces, apply
from wassermark.meaning_contrast import Contrast


class Gated(LinkProfile):
    def __init__(self, p, b):
        super().__init__(p, b)
        self.gates = Contrast(p)

    def _links(self, left, seq, right):
        return self.gates._links(left, seq, right) & self.mask


def get(p, k):
    if k[0] == "P":
        return Gated(p, int(k[1]))
    if k[0] == "D":
        return LinkProfile(p, int(k[1]))
    return profile(k, p)


def run(source, cache, out, chunk, workers):
    with out.open("w") as f:
        for i, (row, bank) in enumerate(records(source, cache)):
            if i % workers != chunk:
                continue
            t = row["text"]
            p = _pieces(t)
            style = ReviewCost(t)
            data = int.from_bytes(Random(154000 + int(row["id"])).randbytes(4), "big")
            results = {}
            for k in ("I", "V", "R", "P4", "P5", "P6", "P7", "P8", "D5", "D7"):
                pr = get(p, k)
                extra = pr.layer.r if hasattr(pr, "layer") else 0
                opts, edits = columns(pr, bank, 96)
                opts = [
                    replace(
                        c, cost=round(c.cost + style.local(e) + surcharge(e.kind), 4)
                    )
                    for c, e in zip(opts, edits)
                ]
                cap = capacity(opts)
                start = pr.value()
                for g in (0, 10, 11, 13):
                    width = extra + g + 32
                    target = (start ^ (data << (g + extra))) % (1 << width)
                    picked = select(opts, target, width) if cap + 5 >= width else None
                    if picked:
                        chosen = tuple(
                            sorted((edits[j] for j in picked), key=lambda e: e.start)
                        )
                        nt = apply(t, chosen)
                        assert get(_pieces(nt), k).value() % (1 << width) == (
                            data << (g + extra)
                        )
                        results[k + ":" + str(g)] = [len(chosen), style.price(chosen)]
            print(json.dumps({"id": row["id"], "results": results}), file=f, flush=True)
            print(i, end=" ", flush=True)


def report(paths):
    rows = [
        json.loads(line)["results"]
        for path in paths
        for line in path.read_text().splitlines()
    ]
    for k in ("I", "V", "R", "P4", "P5", "P6", "P7", "P8", "D5", "D7"):
        vals = []
        for g in (0, 10, 11, 13):
            r = [item[k + ":" + str(g)] for item in rows if k + ":" + str(g) in item]
            vals.append((len(r), *[round(median(t), 1) for t in zip(*r)]))
        print(k, vals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "cache", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
