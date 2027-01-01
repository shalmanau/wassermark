"""Measure delivery and the reliability/cost tradeoff on the old S193 development set."""

from collections import Counter
import json
from pathlib import Path
from random import Random
from time import perf_counter
from statistics import median
import argparse

from research.communication194.geometry import records
from research.mixture196.pilot import corruptions
from wassermark.meaning_message import pack
from wassermark.meaning_channel import recover, Found
from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_transport import write


def run(source, cache, out):
    with out.open("w") as f:
        for i, (row, bank) in enumerate(records(source, cache)):
            text = row["text"]
            did = row["id"]
            style = ReviewCost(text)
            rng = Random(154000 + int(did))
            for label, message in (
                ("32", rng.randbytes(4).hex()),
                ("40", rng.randbytes(5).hex()),
                ("phrase", "встретимся завтра"),
                ("word", "спасибо"),
            ):
                options = {}
                then = perf_counter()
                q = write(text, message, bank, trace=options)
                cost = perf_counter() - then
                brief = dict(
                    i=i,
                    label=label,
                    bits=pack(message)[1],
                    cost=cost,
                    opts={
                        k: [style.price(z.edits), len(z.edits)]
                        for k, z in options.items()
                    },
                )
                if q:
                    got = recover(q.text)
                    assert (
                        isinstance(got, Found)
                        and got.message == message
                        and not got.corrected
                    )
                    brief.update(
                        mode=got.method, price=style.price(q.edits), n=len(q.edits)
                    )
                    for key, x in corruptions(q.text, did):
                        y = recover(x)
                        brief[key] = (
                            ("ok" if y.message == message else "wrong")
                            if isinstance(y, Found)
                            else "miss"
                        )
                print(json.dumps(brief), file=f, flush=True)
            print(i, end=" ", flush=True)
    table(out)


def table(out):
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    for label in dict.fromkeys(r["label"] for r in rows):
        a = [r for r in rows if r["label"] == label]
        b = [r for r in a if "mode" in r]
        print(
            label,
            len(a),
            len(b),
            Counter(r["mode"] for r in b),
            Counter(k for r in a for k in r["opts"]),
            [
                sum(r[k] == "ok" for r in b)
                for k in ("word", "drop", "group", "three0", "three1", "three2")
            ],
            round(median(r["cost"] for r in a), 3),
            *[round(median(r[k] for r in b), 1) for k in ("n", "price") if b],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "cache", "out"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
