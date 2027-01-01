"""Measure exact structural retention on the frozen I195 two-cohort runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from time import process_time

from .bench import model, read
from .local import local
from .report import MODES, load
from .second import CASES


def summary(base, name):
    profile = model(name, base)
    work = []
    timings = []
    n = 0
    for cohort in CASES:
        for i in range(3):
            records = load(base / f"{cohort}-{name}-32-1000-{i}-8-0.json")["records"]
            n += len(records)
            for x in records:
                if not x["sent"]:
                    continue
                did = x["id"]
                text = (base / "covers" / f"{name}-32-1000-{i}-{did}.txt").read_text()
                payload = int.from_bytes(Random(154000 + i + int(did)).randbytes(4), "big")
                assert read(text, 32, profile) == payload
                start = process_time()
                proof = local(text, profile)
                timings.append(1000 * (process_time() - start))
                work.append(
                    dict(
                        id=did,
                        seed=i,
                        exposed=proof.total,
                        same=proof.same,
                        lower=[round(q, 10) for q in proof.rates],
                        sampled=[x["attacks"].get(k + ".right", 0) / 8 for k in MODES],
                    )
                )

    def avg(k):
        return [round(mean(v), 7) for v in zip(*(row[k] for row in work))]

    def tot(k):
        return [sum(v) for v in zip(*(row[k] for row in work))]

    score = dict(
        n=n,
        sent=len(work),
        exposed=tot("exposed"),
        same=tot("same"),
        lower=avg("lower"),
        sampled=avg("sampled"),
        conditional=mean(avg("lower")),
        rate=mean(avg("lower")) * len(work) / n,
        median_cpu_ms=round(median(timings), 3),
        max_cpu_ms=round(max(timings), 3),
    )
    print(name, score, flush=True)
    return dict(summary=score, records=work)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("base", type=Path)
    a.add_argument("output", type=Path)
    args = a.parse_args()
    args.output.write_text(
        json.dumps(dict(order=MODES, profiles={m: summary(args.base, m) for m in ("I", "C")}))
        + "\n"
    )
