"""Increment of reviewed S103 over all structurally compatible S96 proposals."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from research.meaning_constructions.review import shape
from wassermark.meaning_constructions import construction_edits
from wassermark.meaning_editor import local_edit
from .census import dump
from .review import accept, decode, sampling


def measure(pilot, pairs, grades):
    raw = pairs.read_bytes()
    if pilot["diagnostic"] or hashlib.sha256(raw).hexdigest() != pilot["pairs_sha256"]:
        raise ValueError("Expected complete production-mode experiment")
    rows = json.loads(raw)
    order, registry = sampling(rows, 80)
    marks = decode(rows, order, grades)
    cells = defaultdict(list)
    for i in registry["strict"]:
        if accept(marks[i]):
            row = rows[i]
            cells[row["doc"],row["sentence"]].append(row)
    prior = []
    additions = []
    change = 0.
    for (doc, i), added in cells.items():
        source = added[0]["original"]
        prior_texts = set()
        for e in construction_edits(source):
            item = local_edit(source, e.text, 0, e.kind, e.cost)
            if item is not None and e.text not in prior_texts:
                prior.append(dict(doc=doc, sentence=i, start=item.start, end=item.end))
                prior_texts.add(e.text)
        if prior_texts.intersection(r["edited"] for r in added):
            raise ValueError("Exact duplicate with S96")
        additions.extend(added)
        change += math.log2(1+len(added)/(1+len(prior_texts)))
    words = sum(d["words"] for d in pilot["docs"])
    before, after = shape(prior), shape(prior+additions)
    delta = after["positions"]-before["positions"]
    return dict(words=words, approved=shape(additions), extra_places=delta, additional_bits=round(change, 4),
                extra_segments=after["segments"]-before["segments"],
                extra_per_100=round(100*delta/words, 4))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "pairs", "grades", "output"):
        cli.add_argument(key, type=Path)
    opt = cli.parse_args()
    dump(opt.output, measure(json.loads(opt.pilot.read_bytes()), opt.pairs, opt.grades))
