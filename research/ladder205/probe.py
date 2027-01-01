"""Nonlinear projection after choosing the cheapest local representative."""

from __future__ import annotations

import argparse
from dataclasses import replace
from math import log2
from pathlib import Path
from random import Random
from time import perf_counter
from statistics import median
import json

from research.communication194.geometry import records
from research.communication194.mwriter import local_options, solve
from research.holdout198.attacks import local
from wassermark.meaning_ladder import BITS, GUARD, COLUMNS, correct, fold, project
from wassermark.meaning_text import _pieces, apply
from research.rank201.observe import Project

from wassermark.meaning_contrast import Contrast
from wassermark.meaning_spread import LinkProfile
from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_select import Choice, select


EARLY = frozenset(json.loads(Path(__file__).with_name("early.json").read_bytes()))


def early_observer(p):
    return Project(p, EARLY)


class Inner(LinkProfile):
    def __init__(self, p, mode):
        super().__init__(p, BITS)
        self.source = {"V": Contrast, "N": early_observer}.get(mode)
        self.observer = self.source(p) if self.source else None

    def _links(self, left, seq, right):
        if self.observer is None:
            return super()._links(left, seq, right)
        return self.observer._links(left, seq, right) & self.mask

    def _symbol(self, i, v):
        return v


def grouped(buckets, goal, n):
    ops = []
    table = []
    for i, group in enumerate(buckets):
        for item in group:
            if not item.edits:
                continue
            table.append(Choice(i, i + 1, item.step, item.cost))
            ops.append(item.edits)
    chosen = select(table, goal, n)
    if chosen:
        return [e for j in chosen for e in ops[j]]


def encode(text, geometry, width, message, depth, budget, improve=False):
    origin, buckets = geometry
    check = GUARD + BITS * depth
    n = width + check
    if sum(log2(len(g)) for g in buckets) + 6 < n:
        return
    opts = [
        [replace(op, step=project(op.step, depth)) for op in group] for group in buckets
    ]
    goal = (project(origin, depth) ^ (message << check)) % (1 << n)
    edits = solve(opts, goal, n, budget)
    if improve:
        style = ReviewCost(text)
        second = grouped(opts, goal, n)
        if second and (
            not edits
            or style.price(sorted(second, key=lambda e: e.start))
            < style.price(sorted(edits, key=lambda e: e.start))
        ):
            edits = second
    if edits:
        return apply(text, edits), sorted(edits, key=lambda e: e.start)


def decode(text, mode, width):
    seq = Inner(_pieces(text), mode).symbols()
    val = correct(fold(seq))
    return None if val is None else val.data % (1 << width)


def run(source, cache, dest, budget, modes, improve):
    with dest.open("w") as f:
        for i, (item, bank) in enumerate(records(source, cache)):
            t = item["text"]
            p = _pieces(t)
            style = ReviewCost(t)
            did = item["id"]
            msg = int.from_bytes(Random(154000 + int(did)).randbytes(4), "big")
            results = {}
            for mode in modes:
                pr = Inner(p, mode)
                options = local_options(
                    t, bank, p, tuple(pr.symbols()), pr, COLUMNS, fold
                )
                for k in (16, 32):
                    data = msg % (1 << k)
                    for d in (0, 1, 2):
                        label = f"{mode}{k}-{d}"
                        cell = results[label] = {}
                        start = perf_counter()
                        v = encode(t, options, k, data, d, budget, improve)
                        cell["time"] = round(perf_counter() - start, 5)
                        if not v:
                            continue
                        sent, edits = v
                        assert decode(sent, mode, k) == data
                        cell.update(n=len(edits), risk=style.price(edits))
                        for attack, changed in local(sent, did).items():
                            out = decode(changed, mode, k)
                            cell[attack] = (
                                "ok"
                                if out == data
                                else ("wrong" if out is not None else "miss")
                            )
                            if d == 2 or d == 1 and attack == "group":
                                assert out == data
            print(json.dumps(results), file=f, flush=True)
            print(i, end=" ", flush=True)
    table(dest)


def table(file):
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    for k in rows[0]:
        ok = [r[k] for r in rows if "n" in r[k]]
        print(
            k,
            len(ok),
            *[sum(x[j] == "ok" for x in ok) for j in ("word", "drop", "group")],
            round(sum(r[k]["time"] for r in rows), 2),
            *[round(median(x[j] for x in ok), 1) for j in ("n", "risk") if ok],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "cache", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--budget", type=int, default=17)
    p.add_argument("--modes", nargs="+", default=["N", "V", "F"])
    p.add_argument("--improve", action="store_true")
    run(**vars(p.parse_args()))
