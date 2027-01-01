"""Addressed profile on known documents. Perturbations are applied to strings."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import median

from research.communication194.geometry import records
from research.holdout198.attacks import position
from research.meaning_native.experiment import trials
from research.mixture196.pilot import corruptions
from wassermark.meaning_anchor import Anchored, read_fixed
from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_text import _pieces, apply


def damage(t, did):
    yield from corruptions(t, did)
    p, j, idx = position(t, did)
    last = idx[-1]
    yield "last", t[: p.starts[last]] + "иначе" + t[p.ends[last] :]
    groups = []
    for i, word in enumerate(p.tokens):
        if p.groups[i] == len(groups):
            groups.append([])
        groups[-1].append(word)
    yield "reverse", ". ".join(" ".join(s) for s in reversed(groups))
    yield "add", "Совершенно новая фраза. " + t


def run(source, cache, out):
    results = {}
    for item, bank in records(source, cache):
        did = item["id"]
        msg = int(dict(trials(did))["raw0"], 16)
        t = item["text"]
        p = _pieces(t)
        style = ReviewCost(t)
        results[did] = {}
        for bits in (16, 32):
            target = msg & ((1 << bits) - 1)
            for b, m in ((5, 5), (5, 6), (5, 7), (6, 6), (6, 7)):
                for sparse in (True, False):
                    name = ("S" if sparse else "F") + f"{b}{m}-{bits}"
                    record = results[did][name] = {}
                    pr = Anchored(p, b, m, sparse=sparse)
                    guard = 12
                    width = bits + guard + pr.layer.r
                    need = (pr.value() ^ (target << (guard + pr.layer.r))) & (
                        (1 << width) - 1
                    )
                    choices, variants = pr.columns(bank, width)
                    picks = min(
                        style.search(choices, variants, need, width),
                        key=style.price,
                        default=None,
                    )
                    if not picks:
                        continue
                    marked = apply(t, picks)
                    value = read_fixed(marked, bits, guard, b, m, sparse=sparse)
                    assert value == target
                    record.update(n=len(picks), risk=style.price(picks))
                    for key, text in damage(marked, did):
                        y = read_fixed(text, bits, guard, b, m, sparse=sparse)
                        record[key] = (
                            "ok"
                            if y == target
                            else ("wrong" if y is not None else "miss")
                        )
                        if key in ("reverse", "group", "add"):
                            assert y == target, (did, name, key, y, target)
                        if key == "last":
                            y = read_fixed(
                                text, bits, guard, b, m, sparse=sparse, retry=True
                            )
                            record["list"] = (
                                "ok"
                                if y == target
                                else ("wrong" if y is not None else "miss")
                            )
    for label in next(iter(results.values())):
        cells = [v[label] for v in results.values() if "n" in v[label]]
        print(
            label,
            len(cells),
            *[
                sum(r[k] == "ok" for r in cells)
                for k in ("word", "drop", "group", "last", "list")
            ],
            round(sum(r[f"three{i}"] == "ok" for r in cells for i in range(3)) / 3, 2),
            *(
                [round(median(r[k] for r in cells), 1) for k in ("n", "risk")]
                if cells
                else []
            ),
            flush=True,
        )
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("source", "cache", "out"):
        p.add_argument(a, type=Path)
    run(**vars(p.parse_args()))
