"""Centre-only and centre-or-shell on the same packet, code and bank."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median
import json
from time import perf_counter
from random import Random

from research.communication194.geometry import records
from research.holdout198.attacks import local
from wassermark.meaning_reviewcost import ReviewCost, surcharge
from wassermark.meaning_select import capacity, select
from wassermark.meaning_boundary import columns
from wassermark.meaning_text import _pieces, apply
from wassermark.meaning_spread import LinkProfile, candidates
from wassermark.meaning_rank import Ranked
from wassermark.meaning_contrast import Contrast
from .packing import best, ball


class Code(LinkProfile):
    def __init__(self, p, mode):
        super().__init__(p, int(mode[1:]))
        self.pr = {"N": Ranked, "V": Contrast}.get(mode[0], lambda _: None)(p)

    def _links(self, left, seq, right):
        return (
            self.pr._links(left, seq, right) & self.mask
            if self.pr is not None
            else super()._links(left, seq, right)
        )


def read(t, mode, guard):
    pr = Code(_pieces(t), mode)
    seen = next(candidates(tuple(pr.symbols()), pr.layer.b, guard, sync=False), None)
    if seen:
        return seen.data % (1 << 32), seen.repair


def trial(t, mode, guard, msg, did, bank, p, style, tries):
    pr = Code(p, mode)
    r = pr.layer.r
    width = 32 + r + guard
    need = (pr.value() ^ (msg << (r + guard))) % (1 << width)
    options, variants = columns(pr, bank, width)
    out = {}
    if (capacity(options) + 6 < width - r) or not options:
        return out
    weighted = [
        replace(c, cost=round(c.cost + style.local(e) + surcharge(e.kind), 4))
        for c, e in zip(options, variants)
    ]
    centre = select(weighted, need, width) if capacity(options) + 5 >= width else None
    if centre:
        chosen = sorted((variants[j] for j in centre), key=lambda e: e.start)
        out["centre"] = True
    else:
        solution = best(options, variants, need, ball(pr, width), style, tries, depth=2)
        if not solution:
            return out
        score, chosen, index = solution
        out["centre"] = index is None
        out["zone"] = index
    marked = apply(t, chosen)
    got, shape = read(marked, mode, guard)
    assert got == msg and out["centre"] == (shape == "clean")
    out.update(cost=style.price(chosen), n=len(chosen))
    attacks = local(marked, did)
    rest = list(chosen)
    del rest[Random(198781 + int(did)).randrange(len(rest))]
    attacks["undo"] = apply(t, rest)
    for k, z in attacks.items():
        rec = read(z, mode, guard)
        out[k] = "miss" if not rec else ("ok" if rec[0] == msg else "wrong")
    return out


def run(source, cache, dest, tries, modes, guards):
    with dest.open("w") as f:
        for i, (item, bank) in enumerate(records(source, cache)):
            did = item["id"]
            t = item["text"]
            p = _pieces(t)
            style = ReviewCost(t)
            data = int.from_bytes(Random(154000 + int(did)).randbytes(4), "big")
            results = {}
            for mode in modes:
                for guard in guards:
                    start = perf_counter()
                    name = f"{mode}-{guard}"
                    rec = trial(t, mode, guard, data, did, bank, p, style, tries)
                    rec["time"] = round(perf_counter() - start, 6)
                    results[name] = rec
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
            sum(r["centre"] for r in ok),
            *[sum(x[j] == "ok" for x in ok) for j in ("word", "drop", "group", "undo")],
            sum(x["word"] == "wrong" for x in ok),
            round(sum(r[k]["time"] for r in rows), 2),
            *[round(median(x[j] for x in ok), 1) for j in ("n", "cost") if ok],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "cache", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--tries", type=int, default=5)
    p.add_argument("--modes", nargs="+", default=["N5", "N7", "V5", "V7", "F7"])
    p.add_argument("--guards", type=int, nargs="+", default=[10, 0])
    run(**vars(p.parse_args()))
