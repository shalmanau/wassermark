"""Measure throughput and local invariance on old public development articles."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median, mean
from random import Random
import json

from research.invariant194.pilot import data, distortions, preserved
from wassermark.meaning_boundary import columns
from wassermark.meaning_channel import profile
from wassermark.meaning_reviewcost import ReviewCost, surcharge
from wassermark.meaning_select import capacity, select
from wassermark.meaning_text import _pieces, apply
from .fit import Rank
from .observe import Project


def inspect(t, did, bank, prof, g, repeat, style):
    rng = Random(154000 + int(did))
    bits = 32 + g
    p = prof.p
    options, variants = columns(prof, bank, bits)
    size = capacity(options)
    rk = Rank()
    rank = rk.gain([c.delta for c in options])
    noise = preserved(prof, list(distortions(p, did, 80)))
    alt = preserved(prof, list(distortions(p, did, 80, True)))
    row = dict(d=did, n=noise, c=alt, cap=size, r=rank, y=[])
    if not repeat or size + 5 < bits:
        return row
    start = prof.value()
    options = [
        replace(c, cost=round(c.cost + style.local(e) + surcharge(e.kind), 4))
        for c, e in zip(options, variants)
    ]
    for j in range(repeat):
        data = int.from_bytes(rng.randbytes(4), "big")
        target = (start ^ (data << g)) % (1 << bits)
        picked = select(options, target, bits)
        if picked:
            chosen = tuple(sorted((variants[i] for i in picked), key=lambda e: e.start))
            nt = apply(t, chosen)
            public = (
                Project(_pieces(nt), prof.active)
                if isinstance(prof, Project)
                else type(prof)(_pieces(nt))
            )
            assert public.value() % (1 << bits) == (data << g)
            row["y"].append(
                [
                    j,
                    len(chosen),
                    style.price(chosen),
                    preserved(public, list(distortions(public.p, did, 32))),
                ]
            )
    return row


def report(rows, repeat):
    hits = [e for r in rows for e in r["y"]]
    return [
        round(x, 3)
        for x in (
            median(r["cap"] for r in rows),
            sum(r["r"] >= 43 for r in rows),
            mean(r["n"][1] for r in rows),
            mean(r["n"][0] for r in rows),
            mean(r["c"][1] for r in rows),
            len(hits),
            sum(e[3][1] for e in hits),
            sum(e[3][0] for e in hits),
        )
    ]


def run(root, dir, guard, repeat, disjoint, labels, sets, extended=False):
    corpus = [row for set_ in sets for row in data(root, set_, dir)]
    original = [(_pieces(t), ReviewCost(t)) for _, t, _ in corpus]
    chosen = json.loads(
        (dir / f"presets{'e' if extended else int(disjoint)}.json").read_bytes()
    )
    for name in ([] if disjoint else ["I", "V"]) + list(chosen):
        if labels and name not in labels:
            continue
        active = frozenset(chosen[name]) if name in chosen else None
        rows = []
        for (did, t, bank), (p, style) in zip(corpus, original):
            pr = profile(name, p) if active is None else Project(p, active)
            rows.append(inspect(t, did, bank, pr, guard, repeat, style))
        (dir / f"valid-{name}-{guard}-{repeat}.json").write_text(
            json.dumps(rows, ensure_ascii=False)
        )
        print(name, *report(rows, repeat), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dir", type=Path)
    p.add_argument("--guard", type=int, default=11)
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--extended", action="store_true")
    p.add_argument("--disjoint", action="store_true")
    p.add_argument("--labels", nargs="*")
    p.add_argument("--sets", nargs="+", default=["test", "monitor"])
    run(**vars(p.parse_args()))
