"""Rate and reach probe, given identical alternatives and a specified length."""

import argparse
from dataclasses import replace
from pathlib import Path
import json
from statistics import median
from time import perf_counter

from research.communication194.geometry import records
from research.meaning_native.experiment import trials
from wassermark.meaning_boundary import columns
from wassermark.meaning_reviewcost import ReviewCost, surcharge
from wassermark.meaning_select import select, capacity
from wassermark.meaning_spread import LinkProfile, read_fixed, candidates, Layer
from wassermark.meaning_text import Encoded, _pieces, apply


def write(text, bank, payload, bits, guard=10, b=5, style=None):
    if not style:
        style = ReviewCost(text)
    p = _pieces(text)
    pr = LinkProfile(p, b)
    width = bits + guard + pr.layer.r
    goal = payload << (guard + pr.layer.r)
    target = (pr.value() ^ goal) & ((1 << width) - 1)
    choices, variants = columns(pr, bank, width)
    if not choices or capacity(choices) + 6 < width:
        return
    choices = [
        replace(c, cost=round(c.cost + style.local(e) + surcharge(e.kind), 4))
        for c, e in zip(choices, variants, strict=True)
    ]
    take = select(choices, target, width)
    if take:
        edits = tuple(sorted((variants[i] for i in take), key=lambda e: e.start))
        marked = apply(text, edits)
        reading = read_fixed(marked, bits, guard, b)
        assert reading and reading.data == payload and reading.repair == "clean"
        return Encoded(marked, edits, True, width)


def exercise():
    for n in (16, 32, 63, 64, 65, 123):
        layer = Layer(n)
        word = 0x9BE54001 << layer.r
        for i in range(n):
            for d in range(32):
                assert layer.locate(word ^ layer.column(i, d)) == (word, bool(d))


def run(source, cache, out):
    exercise()
    rows = {}
    for item, bank in records(source, cache):
        did = item["id"]
        msg = int(dict(trials(did))["raw0"], 16)
        text = item["text"]
        style = ReviewCost(text)
        rows[did] = {}
        for bits, guard, b in [(16, 10, 5), (24, 10, 5), (32, 10, 5), (32, 0, 5)] + [
            (32, g, b) for g in (10, 0) for b in (3, 4, 6, 7)
        ]:
            target = msg & ((1 << bits) - 1)
            start = perf_counter()
            result = write(text, bank, target, bits, guard, b, style)
            seconds = round(perf_counter() - start, 5)
            row = dict(edits=len(result.edits) if result else 0, seconds=seconds)
            rows[did][f"{bits}+{guard}/{b}"] = row
            if result and b == 5:
                seq = tuple(LinkProfile(_pieces(result.text), b).symbols())
                for key in ("del", "insert", "sub"):
                    ok = wrong = 0
                    for i in range(len(seq)):
                        mod = {
                            "sub": seq[:i] + (seq[i] ^ 5,) + seq[i + 1 :],
                            "del": seq[:i] + seq[i + 1 :],
                            "insert": seq[:i] + (i % 32,) + seq[i:],
                        }[key]
                        readings = {
                            r.data & ((1 << bits) - 1)
                            for r in candidates(mod, b, guard)
                        }
                        ok += readings == {target}
                        wrong += len(readings) == 1 and readings != {target}
                    row[key] = [ok, wrong, len(seq)]
    for label in next(iter(rows.values())):
        cells = [v[label] for v in rows.values()]
        ok = [r["edits"] for r in cells if r["edits"]]
        print(
            label,
            len(ok),
            median(ok) if ok else "-",
            round(sum(r["seconds"] for r in cells), 3),
            [
                [sum(row[k][j] for row in cells if k in row) for j in range(3)]
                for k in ("del", "insert", "sub")
            ],
            flush=True,
        )
    out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("source", "cache", "out"):
        p.add_argument(a, type=Path)
    run(**vars(p.parse_args()))
