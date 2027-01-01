"""Measure additive labels on a text-only forward orbit. No inverse edge lookups."""

from pathlib import Path
import argparse
import json
from random import Random

from research.mixtures212.algebra import span
from research.mixtures212.probe import article, materialize, project, write
from research.mixtures212.voices import entries
from wassermark.meaning_text import apply, Edit
from .graph import Multi, separated, available, CLOSE, dangling
from .walks import next_parts
from .observation import table


def exact(rows, width):
    """Minimum additive edit price for EVERY projected value; one option per row."""
    import numpy as np

    if not 1 <= width <= 16:
        raise ValueError("full DP limited to 16 bits")
    domain = np.arange(1 << width)
    costs = np.full(len(domain), np.inf)
    costs[0] = 0
    history = []
    for group in rows:
        prior = costs
        costs = np.full(len(domain), np.inf)
        rec = np.full(len(domain), -1, dtype=np.int16)
        for i, v in enumerate(group):
            fresh = prior[domain ^ v.original] + v.cost
            improve = fresh < costs
            rec[improve] = i
            costs[improve] = fresh[improve]
        history.append(rec)

    def back(target):
        if not np.isfinite(costs[target]):
            return
        take = []
        for group, rec in reversed(list(zip(rows, history, strict=True))):
            i = int(rec[target])
            assert i >= 0
            v = group[i]
            target ^= v.original
            take.append(v)
        assert not target
        return take[::-1]

    return int(np.isfinite(costs).sum()), back


def restrict(doc, groups):
    """Eliminate even possible cross-sentence quote matches in either variant."""
    closers = set()
    out = []
    for (vs, gap, _), g in reversed(list(zip(entries(doc), groups, strict=True))):
        if "\n" in gap or "\r" in gap:
            closers = set()
        keep = []
        extra = set()
        for v in g:
            both = [vs[v.j][k] for k in ("text", "after")]
            if not any("\n" in z or "\r" in z or dangling(z) & closers for z in both):
                keep.append(v)
                for z in both:
                    extra.update(set(z) & set(CLOSE.values()))
        closers.update(extra)
        out.append(keep)
    return out[::-1]


def draw(doc, bits):
    return Random(212000 + int(doc["id"])).getrandbits(bits)


def measure(doc, groups, reader, F, width, guard):
    bits = width - guard
    target = draw(doc, bits) << guard
    use = restrict(doc, [[v for v in g if not v.drift] for g in project(groups, width)])
    result = dict(
        width=width,
        guard=guard,
        target=target,
        empty=sum(not g for g in use),
        present=False,
    )
    if result["empty"]:
        return result
    rank = len(span([v.original ^ g[0].original for g in use for v in g[1:]]))
    result["rank"] = rank
    if width <= 16:
        count, back = exact(use, width)
        result["reachable"] = count
        result["reachable_payloads"] = (
            count
            if not guard
            else sum(back(m << guard) is not None for m in range(1 << bits))
        )
        values = back(target)
    else:
        values = write(use, target, width, False)
    if not values:
        return result
    assert separated(doc, values)
    ops = [
        Edit(**vs[v.j]["edit"])
        for (vs, _, _), v in zip(entries(doc), values, strict=True)
        if v.j
    ]
    marked = materialize(doc, values, 0)
    assert marked == apply(doc["text"], ops)
    pieces = [vs[v.j] for (vs, _, _), v in zip(entries(doc), values, strict=True)]
    assert next_parts(marked) == [" ".join(v["text"].split()) for v in pieces]
    assert all(F(" ".join(v["text"].split())) == v["after"] for v in pieces)
    # Verify a clean, a fully rewritten and eight independently mixed receipts.
    rng = Random(214000 + int(doc["id"]))
    for mask in [0, -1] + [rng.getrandbits(len(use)) for _ in range(8)]:
        s = materialize(doc, values, mask)
        expected = [
            t
            for i, v in enumerate(pieces)
            for t in next_parts(v["after" if mask >> i & 1 else "text"])
        ]
        assert next_parts(s) == expected
        assert reader.read(s) % (1 << width) == target
    result.update(
        present=True,
        edits=len(ops),
        cost=sum(v.cost for v in values),
        choices=[v.j for v in values],
        changed=sum(v["text"] != v["after"] for v in pieces),
    )
    # A fresh directed reader to count actual calls on a delivered document.
    counts = []
    for mask in [0, -1]:
        probe = Multi(F, reader.depth, reader.mode, emit=reader.emit)
        assert probe.read(materialize(doc, values, mask)) % (1 << width) == target
        counts.append(probe.calls)
    result["reads"] = counts
    return result


def evaluate(doc, F, method, depth, full):
    invoked = {
        " ".join(v["text"].split()) for row in doc["rows"] for v in row["values"]
    }

    def counted(s):
        invoked.add(s)
        return F(s)

    reader = Multi(counted, depth, method)
    groups = available(doc, reader)
    result = dict(
        mode=method, depth=depth, empty=sum(not g for g in groups), calls=len(invoked)
    )
    result["trials"] = [
        measure(doc, groups, reader, F, w, g)
        for w, g in (
            [(8, 0), (12, 0), (16, 0), (16, 8), (20, 0), (24, 0), (32, 0)]
            if full
            else [(8, 0)]
        )
    ]
    return result


def run(root, archive, out, indices, quick=False):
    data = []
    for i in indices:
        doc = article(root, i)
        paths = [archive / f"{i // 5 * 5}.jsonl", archive / f"more{i}.jsonl"]
        F = table([doc], paths).__getitem__
        row = dict(index=i, id=doc["id"], n=len(doc["rows"]), methods=[])
        for depth in [9] if quick else [2, 3, 5, 9]:
            for method in (
                ("cycle", "settled", "last") if depth == 9 else ("cycle", "last")
            ):
                r = evaluate(doc, F, method, depth, depth == 9)
                row["methods"].append(r)
                if depth == 9:
                    print(
                        i,
                        method,
                        r["empty"],
                        r["trials"][0]["empty"],
                        r["calls"],
                        "".join("+" if q["present"] else "." for q in r["trials"]),
                        r["trials"][2].get("reachable"),
                        flush=True,
                    )
        data.append(row)
    out.write_text(json.dumps(data, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "archive", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--quick", action="store_true")
    run(**vars(p.parse_args()))
