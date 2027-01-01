"""Nested search for delivery at an exact centre and with an extra shell."""

from dataclasses import replace
from pathlib import Path
import argparse
import json
from time import perf_counter
from random import Random

from research.communication194.geometry import records
from research.holdout198.attacks import local
from research.holdout198.cache import documents, fetch
from wassermark.meaning_reviewcost import ReviewCost, surcharge
from wassermark.meaning_select import select
from wassermark.meaning_boundary import columns
from wassermark.meaning_text import _pieces, apply
from wassermark.meaning_native import safe_bank, prepare
from wassermark.meaning_channel import recover, Found
from .probe import Code, read
from .packing import best, ball


def locate(text, mode, guard):
    if (mode, guard) == ("V5", 10):
        f = recover(text)
        if isinstance(f, Found) and not f.tentative:
            return f.message
    else:
        f = read(text, mode, guard)
        if f:
            return format(f[0], "08x")


def stage(text, p, bank, msg, mode, guard, style, tries=5):
    pr = Code(p, mode)
    r = pr.layer.r
    width = 32 + r + guard
    if mode == "V5" and guard == 10 and p.n * 5 < width:
        return
    need = (pr.value() ^ (msg << (r + guard))) % (1 << width)
    options, variants = columns(pr, bank, width)
    if not options:
        return
    weighted = [
        replace(c, cost=round(c.cost + style.local(e) + surcharge(e.kind), 4))
        for c, e in zip(options, variants)
    ]
    exact = select(weighted, need, width)
    direct = []
    if exact:
        direct.append(
            tuple(sorted((variants[j] for j in exact), key=lambda e: e.start))
        )
    strong = best(options, variants, need, (), style, tries, depth=2)
    if strong:
        assert strong[2] is None
        direct.append(strong[1])
    if direct:
        yield "core", min(direct, key=style.price), bool(exact), bool(strong)
        return
    extra = best(options, variants, need, ball(pr, width), style, tries, depth=2)
    if extra:
        yield "shell" if extra[2] is not None else "core", extra[1], False, False


def test_case(t, bank, did):
    p = _pieces(t)
    rng = Random(154000 + int(did))
    msg = int.from_bytes(rng.randbytes(4), "big")
    expected = format(msg, "08x")
    style = ReviewCost(t)
    cases = {}
    for mode, guard in [("V5", 10), ("N7", 0), ("N7", 10)]:
        s = perf_counter()
        q = next(stage(t, p, bank, msg, mode, guard, style), None)
        cases[mode + "-" + str(guard)] = rec = {"seconds": round(perf_counter() - s, 6)}
        if not q:
            continue
        region, edits, sel, basis = q
        z = apply(t, edits)
        val = locate(z, mode, guard)
        if val != expected:
            rec["filtered"] = True
            continue
        data = read(z, mode, guard)
        assert data[0] == msg and (data[1] == "clean") == (region == "core")
        if (mode, guard) == ("V5", 10):
            assert recover(z) == Found(expected, "P", region == "shell")
        rec.update(
            region=region,
            select=sel,
            basis=basis,
            edits=len(edits),
            price=style.price(edits),
        )
        tests = local(z, did)
        rest = list(edits)
        del rest[Random(198781 + int(did)).randrange(len(rest))]
        tests["undo"] = apply(t, rest)
        for k, w in tests.items():
            val = locate(w, mode, guard)
            rec[k] = "ok" if val == expected else ("miss" if val is None else "wrong")
    return cases


def samples(source, cache, reserve):
    if not reserve:
        for record, bank in records(source, cache):
            yield record["id"], 1000, record["text"], bank
    else:
        for index, did, n, text in documents(source, 80, 160, [1000, 750, 500]):
            raw, _ = fetch(cache / str(n) / (did + ".json"), text)
            yield did, n, text, safe_bank(text, prepare(text, raw))


def run(source, cache, dest, reserve):
    with dest.open("w") as f:
        for i, (did, n, t, bank) in enumerate(samples(source, cache, reserve)):
            r = dict(id=did, n=n, cases=test_case(t, bank, did))
            print(json.dumps(r), file=f, flush=True)
            print(i, flush=True)


def table(file):
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    for n in sorted({r["n"] for r in rows}):
        for mode in rows[0]["cases"]:
            group = [r["cases"][mode] for r in rows if r["n"] == n]
            for region in ("core", "shell"):
                subset = [e for e in group if e.get("region") == region]
                print(
                    n,
                    mode,
                    region,
                    len(subset),
                    *[
                        sum(t[key] == "ok" for t in subset)
                        for key in ("word", "drop", "group", "undo")
                    ],
                    sum(t["word"] == "wrong" for t in subset),
                    sum(t["select"] for t in subset),
                    sum(t["basis"] for t in subset),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "cache", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--reserve", action="store_true")
    args = p.parse_args()
    run(**vars(args))
    table(args.dest)
