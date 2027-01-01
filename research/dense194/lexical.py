"""Exploratory calculation of reversible inflected edits, before final screening."""

from pathlib import Path
from dataclasses import replace
import sys
import json
from collections import Counter
from .baselines import dataset
from wassermark import meaning_substitute as sub
from wassermark.meaning_native import _resources


def scan(text, bank, g, base):
    seen = set()
    for op in sub._options(text, bank, g, floor=0.75):
        key = op.start, op.end, op.new
        if key in seen or key in base:
            continue
        x, y = map(sub._norm, (op.old, op.new))
        if not (x.isalpha() and y.isalpha()):
            continue
        px, py = g.parse(x)[0], g.parse(y)[0]
        if px.tag.POS != py.tag.POS or px.tag.POS not in ("ADJF", "ADVB", "VERB", "INFN", "NOUN"):
            continue
        if not sub._safe(op, g):
            continue
        back = replace(
            op, old=op.new, new=op.old, edge=replace(op.edge, old=(op.edge.new,), new=op.edge.old[0])
        )
        if not sub._safe(back, g):
            continue
        pair = sub._key(op)
        p, q = bank.evidence.get(pair, (0, 0))
        r, s = bank.evidence.get(pair[::-1], (0, 0))
        ctx = sub._context(bank, op)
        forward = sub._risk(bank, g, op, ctx)
        backward = sub._risk(bank, g, back, sub._context(bank, back))
        seen.add(key)
        yield dict(
            pair=pair,
            trust=round(op.edge.trust, 2),
            start=op.start,
            end=op.end,
            new=op.new,
            ev=[p + r, q + s],
            pos=px.tag.POS,
            f=round(forward, 3),
            b=round(backward, 3),
            ctx=ctx,
            context=" ".join((*op.left[-4:], op.old, "→", op.new, *op.right[:5])),
        )


def run(folder, inp, base, out):
    bank = sub._load(folder)
    g = _resources(folder).graph
    rows = []
    for doc, text in dataset(inp):
        old = json.loads((base / (doc + ".json")).read_text())["bank"]
        used = {(e["start"], e["end"], e["text"]) for e in old}
        rows.extend(dict(doc=doc, **r) for r in scan(text, bank, g, used))
    with out.open("w") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    for t in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8):
        result = [r for r in rows if min(r["f"], r["b"]) >= t]
        print(
            t,
            len(result),
            Counter(r["pos"] for r in result),
            Counter(tuple(r["pair"]) for r in result).most_common(8),
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
