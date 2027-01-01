"""Measure reachable source mass between an independent and a relaxed edit span."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, mean
from math import log2
from research.communication194.geometry import records
from wassermark.meaning_compact import (
    _Interval,
    _model,
    _Invalid,
    _reverse,
    MAX_BITS,
    pack,
)
from wassermark.meaning_rank import Ranked
from wassermark.meaning_boundary import columns
from wassermark.meaning_text import _pieces
from wassermark.meaning_reviewcost import ReviewCost, surcharge
from wassermark.meaning_select import capacity
from research.balls206.packing import independent
from .ordered import Ordered

WIDTH = 9 + 2 + MAX_BITS
MASK = (1 << WIDTH) - 1
TAG = _reverse(1 << 9, 11) << MAX_BITS


def interval(message):
    prefix = pack(message)
    if prefix is None:
        return
    q = _Interval()
    try:
        assert _model().transfer(q, message) == message
    except _Invalid:
        return
    value, size = prefix
    step = 1 << (MAX_BITS - size)
    start = _reverse(value, size) * step
    assert q.lo <= start < start + step <= q.hi
    return (TAG + start, TAG + start + step), (TAG + q.lo, TAG + q.hi)


def read(v):
    assert (v >> (MAX_BITS)) == 2
    return _model().transfer(_Interval(_reverse(v % (1 << MAX_BITS), MAX_BITS)))


def inspect(t, bank):
    p = _pieces(t)
    pr = Ranked(p)
    style = ReviewCost(t)
    opts, edits = columns(pr, bank, WIDTH)
    price = [c.cost + style.local(e) + surcharge(e.kind) for c, e in zip(opts, edits)]
    order = sorted(range(len(opts)), key=lambda i: (price[i], opts[i].end))
    _, chosen = independent(order, opts)
    origin = _reverse(pr.value() & MASK, WIDTH)
    upper = [_reverse(c.delta, WIDTH) for c in opts]
    lower = [v for j, v in enumerate(upper) if chosen >> j & 1]
    return capacity(opts), Ordered(WIDTH, origin, lower), Ordered(WIDTH, origin, upper)


def evaluate(space, items):
    direct = wide = 0
    for m, cells in items:
        if not cells:
            continue
        indexes = [space.window(*pair) for pair in cells]
        if indexes[0]:
            direct += 1
        if indexes[1]:
            wide += 1
            if not indexes[0]:
                v, _ = space.select(indexes[1].start)
                assert read(v) == m
        assert (
            indexes[1].start <= indexes[0].start <= indexes[0].stop <= indexes[1].stop
        )
    return (direct, wide)


def run(source, cache, words, dest):
    corpus = json.loads(words.read_bytes())
    grouped = {
        str(n): [(m, interval(m)) for k, _, m in corpus if k == n] for n in range(1, 4)
    }
    out = {"dev_sha": sha256(words.read_bytes()).hexdigest(), "length": {}, "rows": []}
    for size, items in grouped.items():
        assert len(items) == 250
        gains = [
            log2((b - a) / (d - c))
            for m, pair in items
            if pair
            for (c, d), (a, b) in [pair]
        ]
        out["length"][size] = dict(
            n=len(gains), mean=mean(gains), max=max(gains), median=median(gains)
        )
    for idx, (r, bank) in enumerate(records(source, cache)):
        cap, lo, hi = inspect(r["text"], bank)
        row = dict(id=r["id"], cap=cap, lower=lo.rank, upper=hi.rank)
        for k, items in grouped.items():
            row[k] = {"lower": evaluate(lo, items), "upper": evaluate(hi, items)}
        out["rows"].append(row)
        print(idx, flush=True)
    for k in grouped:
        print(k, out["length"][k])
        for method in ("lower", "upper"):
            print(method, [sum(r[k][method][i] for r in out["rows"]) for i in range(2)])
    dest.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "cache", "words", "dest"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
