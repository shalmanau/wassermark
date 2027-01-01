"""Simultaneous clean/rewrite and all-subset tests at fixed public widths."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random

from wassermark.meaning_unordered import solve, Option
from wassermark.meaning_text import apply, Edit
from wassermark.meaning_editor import sentences
from .algebra import parity, success, span, spaces, extend
from .voices import value, good, entries, vocabulary


@dataclass(frozen=True)
class Variant:
    j: int
    original: int
    drift: int
    cost: float


def construct(doc, voice):
    rows = []
    for vs, gap, last in entries(doc):
        row = []
        for j, v in enumerate(vs):
            if voice != "words" and not good(v, gap, last):
                continue
            c, f = value(v["text"], voice), value(v["after"], voice)
            row.append(Variant(j, c, c ^ f, v["cost"]))
        rows.append(row)
    return rows


def project(rows, bits):
    mask = (1 << bits) - 1
    return [
        [Variant(v.j, v.original & mask, v.drift & mask, v.cost) for v in group]
        for group in rows
    ]


def write(rows, target, bits, both, space=None):
    origin = 0
    buckets = []
    selected = []
    for i, group in enumerate(rows):
        if space is not None:
            group = [v for v in group if extend(space, v.drift) == space]
        if not group:
            return

        def weight(v):
            return v.original | (v.drift << bits if both else 0)

        base = group[0]
        selected.append(base)
        origin ^= weight(base)
        moves = {0: Option(0, 0, ())}
        for v in group[1:]:
            delta = weight(v) ^ weight(base)
            if delta not in moves:
                moves[delta] = Option(delta, v.cost - base.cost, ((i, v),))
        if len(moves) > 1:
            buckets.append(list(moves.values()))
    steps = solve(buckets, target ^ origin, bits * (1 + both), budget=15)
    if steps is None:
        return
    for i, v in steps:
        selected[i] = v
    assert parity(v.original for v in selected) == target
    if both:
        assert not parity(v.drift for v in selected)
    return selected


def materialize(doc, values, mask):
    if not doc["rows"]:
        return doc["text"]
    return doc["text"][: doc["rows"][0]["start"]] + "".join(
        vs[v.j]["after" if (mask >> i) & 1 else "text"] + gap
        for i, ((vs, gap, _), v) in enumerate(zip(entries(doc), values, strict=True))
    )


def measure(doc, voice, values, bits, target):
    if values is None:
        return None
    d = [v.drift for v in values]
    edits = [
        Edit(**vs[v.j]["edit"])
        for (vs, _, _), v in zip(entries(doc), values, strict=True)
        if v.j
    ]
    out = materialize(doc, values, 0)
    assert out == apply(doc["text"], edits)
    assert [s for a, s in sentences(out)] == [
        vs[v.j]["text"] for (vs, _, _), v in zip(entries(doc), values)
    ]
    for mask in (0, -1, Random(212).getrandbits(len(d))):
        s = materialize(doc, values, mask)
        assert value(s, voice) % (1 << bits) == target ^ parity(
            x for i, x in enumerate(d) if mask >> i & 1
        )
    return dict(
        edits=len(edits),
        choice=[v.j for v in values],
        rank=len(span(d)),
        full=not parity(d),
        affected=sum(bool(v) for v in d),
        p=success(d),
        cost=sum(v.cost for v in values),
    )


def run(doc, voice, bits, rows):
    target = Random(212000 + int(doc["id"])).getrandbits(bits)
    key = dict(bits=bits, target=target)
    groups = project(rows, bits)
    if not all(groups):
        return dict(**key, refusal="boundary")
    deltas = [[v.drift for v in g] for g in groups]
    minima = spaces(deltas, min(4, bits))
    key["minimum"] = min((len(b) for b in minima), default=None)
    key["free"] = sum(any(v.original != g[0].original for v in g) for g in groups)
    for name in ("clean", "paired", "invariant"):
        proposal = write(
            groups, target, bits, name == "paired", () if name == "invariant" else None
        )
        key[name] = measure(doc, voice, proposal, bits, target)
    return key


def article(root, i):
    return json.loads((root / f"{i}.json").read_bytes())


def table(data):
    for k in data[0]["voices"]:
        for j, b in enumerate(data[0]["voices"][k]):
            sub = [v["voices"][k][j] for v in data]
            print(
                k,
                b["bits"],
                sum("refusal" in r for r in sub),
                sum(r.get("minimum") == 0 for r in sub),
                end=" ",
            )
            for name in ("clean", "paired", "invariant"):
                ok = [r[name] for r in sub if r.get(name)]
                print(
                    len(ok),
                    sum(r["full"] for r in ok),
                    *[round(sum(r["p"][p] for r in ok), 3) for p in ("0.05", "0.5")],
                    end="  ",
                )
            print()


def probe(root, out, start, stop, train):
    data = []
    for i in range(start, stop):
        doc = article(root, i)
        if train:
            gates = frozenset(json.loads(train.read_bytes()))
        else:
            others = [article(root, j) for j in range(start, stop) if j != i]
            gates = vocabulary(others, 2, 1.0)
        item = dict(index=i, id=doc["id"], gates=len(gates), voices={})
        for name, voice in (
            ("dense", "dense"),
            ("rank", "rank"),
            ("words", "words"),
            ("stable", gates),
        ):
            rows = construct(doc, voice)
            item["voices"][name] = [run(doc, voice, b, rows) for b in (4, 8, 12, 16)]
        print(i, flush=True)
        data.append(item)
    out.write_text(json.dumps(data, ensure_ascii=False) + "\n")
    table(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=10)
    p.add_argument("--train", type=Path)
    probe(**vars(p.parse_args()))
