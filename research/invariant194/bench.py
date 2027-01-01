"""One fixed-length code per arm. The receiver has no state beyond the published profile."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

from wassermark.meaning_boundary import columns
from wassermark.meaning_junction import CHECK, TAG, Junction
from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_select import capacity
from wassermark.meaning_skeleton import Skeleton
from wassermark.meaning_text import SEED, _pieces, _Profile, apply

from .pilot import data, distortions
from .refine import Gate


def model(name, base):
    if name == "raw":
        return lambda p: _Profile(p, False, SEED)
    if name == "J":
        return Junction
    if name == "H":
        return Skeleton
    if name == "G":
        from .coordinate import Coordinate

        return Coordinate
    if name == "C":
        from wassermark.meaning_contrast import Contrast

        return Contrast
    if name == "I":
        from wassermark.meaning_invariant import Invariant

        return Invariant
    flags = frozenset(json.loads((base / (name + ".rules")).read_text()))
    return lambda p: Gate(p, flags)


def read(text, bits, factory):
    p = _pieces(text)
    if not p.n:
        return None
    x = factory(p).value()
    if x & ((1 << CHECK) - 1) != TAG:
        return None
    return (x >> CHECK) & ((1 << bits) - 1)


def write(text, bank, payload, bits, factory, style):
    p = factory(_pieces(text))
    width = bits + CHECK
    active, variants = columns(p, bank, width)
    upper = capacity(active)
    need = (p.value() ^ (payload << CHECK) ^ TAG) & ((1 << width) - 1)
    pick = min(style.search(active, variants, need, width), key=style.price, default=None)
    if not pick:
        return upper, None
    output = apply(text, pick)
    got = read(output, bits, factory)
    if got != payload:
        raise ArithmeticError("inconsistent deltas")
    return upper, (output, len(pick), style.price(pick))


def local_channel(text, did, n, seed=0):
    p = _pieces(text)
    for j, w in distortions(p, int(did) + seed, n):
        a, b = p.starts[j], p.ends[j]
        yield ("delete", text[:a] + text[b:])
        yield ("replace", text[:a] + w + text[b:])
        yield ("insert", text[:a] + w + " " + text[a:])


def mistakes(text, did, bits, payload, factory, n, seed=0):
    out = Counter()
    for tag, edited in local_channel(text, did, n, seed):
        x = read(edited, bits, factory)
        status = "right" if x == payload else "wrong" if x is not None else "absent"
        out[tag + "." + status] += 1
    return dict(out)


def subset(rows, limit):
    for did, text, bank in rows:
        p = _pieces(text)
        if limit < len(p.tokens):
            text = text[: p.ends[limit - 1]]
            bank = tuple(e for e in bank if e.end <= len(text))
        yield did, text, bank


def report(records, n):
    total = len(records)
    sent = [r for r in records if r["sent"]]

    def stat(name):
        return round(median(x[name] for x in sent), 3) if sent else None

    counts = Counter()
    for record in sent:
        counts.update(record["attacks"])
    return dict(
        texts=total,
        sent=len(sent),
        clean_match=sum(r["original"] for r in records),
        capacity=round(median(r["upper"] for r in records), 3),
        k=stat("k"),
        price=stat("price"),
        ms=stat("ms"),
        attacks=dict(sorted(counts.items())),
        exact_per_attempt=[
            round(counts[name + ".right"] / n / total, 4)
            for name in ("delete", "replace", "insert")
        ],
        exact_per_success=[
            round(counts[name + ".right"] / n / len(sent), 4)
            for name in ("delete", "replace", "insert")
        ]
        if sent
        else None,
    )


def benchmark(rows, names, base, bits, limit, n, seed=0, save=None):
    rows = list(subset(rows, limit))
    styles = {d: ReviewCost(text) for d, text, _ in rows}
    for name in names:
        factory = model(name, base)
        records = []
        for did, text, bank in rows:
            payload = int.from_bytes(Random(154000 + seed + int(did)).randbytes(bits // 8), "big")
            clean = read(text, bits, factory)
            before = perf_counter()
            cap, result = write(text, bank, payload, bits, factory, styles[did])
            elapsed = 1000 * (perf_counter() - before)
            row = dict(
                id=did, original=clean is not None, upper=round(cap, 3), sent=result is not None
            )
            if result:
                changed, k, price = result
                if save:
                    (save / f"{name}-{bits}-{limit}-{seed}-{did}.txt").write_text(changed)
                assert (
                    read(" ".join(changed.lower().replace("ё", "е").split()), bits, factory)
                    == payload
                )
                err = mistakes(changed, did, bits, payload, factory, n, seed)
                row.update(k=k, price=price, ms=round(elapsed, 3), attacks=err)
            records.append(row)
        totals = report(records, n)
        print(
            name,
            bits,
            limit,
            seed,
            totals["sent"],
            totals["capacity"],
            totals["k"],
            totals["price"],
            totals["exact_per_attempt"],
            totals["exact_per_success"],
            flush=True,
        )
        yield name, dict(totals=totals, records=records)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("base", type=Path)
    a.add_argument("--cohort", default="dev")
    a.add_argument("--models", nargs="+", default=["raw", "J", "I"])
    a.add_argument("--n", type=int, default=4)
    a.add_argument("--bits", type=int, default=32)
    a.add_argument("--limit", type=int, default=1000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--save", action="store_true")
    a.add_argument("--first", type=int, default=0)
    args = a.parse_args()
    save = args.base / "covers" if args.save else None
    if save:
        save.mkdir(exist_ok=True, parents=True)
    rows = list(data(args.root, args.cohort, args.base))
    if args.first:
        rows = rows[: args.first]
    for name, result in benchmark(
        rows, args.models, args.base, args.bits, args.limit, args.n, args.seed, save
    ):
        dest = (
            args.base
            / f"{args.cohort}-{name}-{args.bits}-{args.limit}-{args.seed}-{args.n}-{args.first}.json"
        )
        dest.write_text(json.dumps(result, ensure_ascii=False) + "\n")
