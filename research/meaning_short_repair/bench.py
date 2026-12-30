"""Measure reachable variants, protected writes, costs and unmarked observations."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from math import log2
from time import process_time

from .sources import sources, VOCAB, KEYS
from wassermark import meaning_text as old
from wassermark import meaning_short_repair as new
from wassermark.meaning_select import capacity, select
from wassermark.word_payload import BinaryBasis

BASE = ("q6", "q5", "q4", "q3", "q2", "mix5", "mix4", "mix3", "mix2", "mix", "reserve")
EXTRA = ("binary", "poly1", "long4", "short4", "lengths", "lexical", "order4", "orderfit")
SCHEMES = BASE + EXTRA
FAMILIES = ("fast", "s89", "bank2", "s108", "s90", "s96s99", "joint", "s99")
MESSAGES = ("h", "hu")


def paths(p, cols):
    """Exact cardinality of each single-group alphabet under interval conflicts."""
    groups = defaultdict(list)
    for c in cols:
        groups[p.groups[c.start]].append(c)
    total = 0.0
    for group in groups.values():
        group.sort(key=lambda c: c.end)
        ends = []
        states = [{0}]
        for c in group:
            prev = states[bisect_right(ends, c.start)]
            states.append(states[-1] | {x ^ c.delta for x in prev})
            ends.append(c.end)
        assert len(states[-1]) <= 64
        total += log2(len(states[-1]))
    return len(groups), total


def task(doc, p, k, key, scheme):
    profile = new._Profile(p, key, scheme, vocabulary=VOCAB)
    spec = profile.spec
    value = profile.value()
    profile.value = lambda: value
    if scheme == "q6":
        reference = old._Profile(p, True, key)
        assert value == reference.value() and profile.read() == reference.read()
    initial, _ = old._options(p, profile, doc.edits, old.WIDTH)
    geometry = capacity(initial)
    active, reachable = paths(p, initial)
    assert reachable <= geometry+1e-8
    info = dict(family=doc.family, doc=doc.label, n=p.n, key=k, scheme=scheme, base=spec.base,
                extra=spec.extras, g=spec.check, spare=int(spec.reserve),
                active=active, options=len(initial), paths=round(geometry, 4), bits=round(reachable, 4),
                read=int(profile.read() is not None))
    for msg in MESSAGES:
        width = spec.check + old.serialize(msg)[1] - spec.free(msg)
        sol = dict(width=width, rank=0, in_span=0, success=0, price="", count="", selected="", sha256="")
        problem = new._problem(profile, doc.edits, msg)
        if problem:
            choices, edits, target, w = problem
            assert w == width
            basis = BinaryBasis()
            for j, c in enumerate(choices):
                basis.add(c.delta, j)
            sol["rank"] = basis.rank
            sol["in_span"] = int(not basis.reduce(target)[0])
            if geometry+5 >= width and sol["in_span"]:
                indices = select(choices, target, width)
                if indices is not None:
                    chosen = tuple(sorted((edits[i] for i in indices), key=lambda e: e.start))
                    text = old.apply(doc.text, chosen)
                    read = new.decode(text, key=key, scheme=scheme, vocabulary=VOCAB)
                    assert read == old.Decoded(msg, True)
                    if scheme == "q6":
                        assert old.decode(text, key=key) == read
                    sol.update(success=1, price=round(sum(x.cost for x in chosen), 4), count=len(chosen),
                               selected=" ".join(str(doc.edits.index(e)) for e in chosen),
                               sha256=sha256(text.encode()).hexdigest())
        info.update({msg+"_"+field: x for field, x in sol.items()})
    return info


def run(doc, schemes):
    p = old._pieces(doc.text)
    for k, key in enumerate(KEYS):
        seen = {}
        for scheme in schemes:
            spec = new.schedule(p.n, scheme)
            if spec not in seen:
                seen[spec] = task(doc, p, k, key, scheme)
            yield dict(seen[spec], scheme=scheme)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--families", nargs="+", default=FAMILIES)
    parser.add_argument("--schemes", nargs="+", default=SCHEMES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {}
    streams = {}
    try:
        for doc in sources(args.root, args.families):
            family = doc.family
            if family not in streams:
                streams[family] = (args.output/(family+".csv")).open("w", newline="")
                metadata[family] = []
            start = process_time()
            metadata[family].append(doc.information())
            schemes = [s for s in args.schemes if s not in EXTRA
                       or (family in ("fast", "bank3") and metadata[family][-1]["n"] >= 64)]
            rows = list(run(doc, schemes))
            writer = csv.DictWriter(streams[family], fieldnames=list(rows[0]), lineterminator="\n")
            if len(metadata[family]) == 1:
                writer.writeheader()
            writer.writerows(rows)
            streams[family].flush()
            summary = [(s, sum(t["h_success"] for t in rows if t["scheme"] == s),
                        sum(t["hu_success"] for t in rows if t["scheme"] == s)) for s in schemes]
            print(family, doc.label, round(process_time()-start, 3),
                  [r for r in summary if sum(r[1:])], flush=True)
    finally:
        for name, stream in streams.items():
            stream.close()
            (args.output/(name+".json")).write_text(json.dumps(metadata[name], indent=2)+"\n")


if __name__ == "__main__":
    main()
