"""Direct, one-pass searches on opened documents. Not a test set."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean, median

from wassermark.meaning_boundary import columns
from wassermark.meaning_junction import CHECK, TAG
from wassermark.meaning_reviewcost import ReviewCost, surcharge
from wassermark.meaning_select import capacity, select
from wassermark.meaning_text import _pieces, apply

from .bench import model, read
from .extra import TUNINGS, Supplement
from .pilot import data, distortions, preserved


def evaluate(rows, names, base, seeds, factory=None, save="ablate"):
    cases = []
    for did, text, bank in rows:
        p = _pieces(text)
        style = ReviewCost(text)
        priced = tuple(
            replace(e, cost=round(e.cost + style.local(e) + surcharge(e.kind), 4)) for e in bank
        )
        cases.append((did, text, p, priced))
    for name in names:
        if name in {"raw", "J", "I"}:
            current = model(name, base)
        elif factory:
            current = factory(name)
        else:

            def current(p):
                return Supplement(p, TUNINGS[name])

        results = []
        for did, text, p, bank in cases:
            pr = current(p)
            opts, variants = columns(pr, bank, 44)
            cap = capacity(opts)
            val = pr.value()
            for seed in range(seeds):
                goal = int.from_bytes(Random(154000 + seed + int(did)).randbytes(4), "big")
                need = (val ^ (goal << CHECK) ^ TAG) & ((1 << 44) - 1)
                pick = select(opts, need, 44) if cap >= 39 else None
                if not pick:
                    results.append(dict(id=did, seed=seed, ok=False))
                    continue
                chosen = [variants[i] for i in pick]
                out = apply(text, chosen)
                assert read(out, 32, current) == goal
                q = current(_pieces(out))
                channels = preserved(q, distortions(q.p, int(did) + seed, 12))
                results.append(
                    dict(
                        id=did,
                        seed=seed,
                        ok=True,
                        k=len(chosen),
                        price=sum(e.cost for e in chosen),
                        rate=channels,
                    )
                )
        sent = [q for q in results if q["ok"]]
        covered = len(sent) / len(results)
        rates = [round(mean(x), 4) for x in zip(*(q["rate"] for q in sent))]
        summary = dict(
            sent=len(sent),
            n=len(results),
            successful=[sum(q["seed"] == s for q in sent) for s in range(seeds)],
            price=round(median(q["price"] for q in sent), 2),
            k=median(q["k"] for q in sent),
            traffic=rates,
            delivery=round(mean(rates) * covered, 4),
        )
        print(name, summary, flush=True)
        (base / f"{save}-{name}.json").write_text(
            json.dumps(dict(summary=summary, records=results)) + "\n"
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("base", type=Path)
    a.add_argument(
        "--models", nargs="+", default=["raw", "J", "I"] + [x for x in TUNINGS if x != "base"]
    )
    a.add_argument("--seeds", type=int, default=3)
    args = a.parse_args()
    rows = [
        row for subset in ("monitor", "test", "news") for row in data(args.root, subset, args.base)
    ]
    evaluate(rows, args.models, args.base, args.seeds)
