"""One old writer and two extra candidate searches. Only small summaries persist."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

from research.meaning_native.blind import perturbations
from wassermark.meaning_boundary import columns
from wassermark.meaning_native import prepare, write
from wassermark.meaning_pressure import Style
from wassermark.meaning_text import Edit, Encoded, apply, _pieces, words
from .probe import Found, HERE, OFFSETS, TAGS, VARIANTS, profile, project, reads, strong


ROOT = Path("/workspace/scratch/m154")
INPUTS = ("dev", "wiki-extra", "gazeta")
SYSTEMS = VARIANTS + ("search",)
BONUS = {"G": 1.17, "J": 1.17, "H": 1.12, "A": 1.17}


def extra(t, message, bank, style, method):
    pr = profile(_pieces(t), method)
    shift = OFFSETS[method]
    goal = (int(message, 16) << shift) | TAGS[method]
    choices, variants = columns(pr, bank, shift + 32)
    opts = [replace(c, delta=project(c.delta, method)) for c in choices]
    need = project(goal ^ pr.value(), method)
    for edits in style.search(opts, variants, need, 43):
        marked = apply(t, edits)
        if len(words(marked)) >= 900:
            yield Encoded(marked, edits, False, 43)


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (x != y)))
        row = next_row
    return row[-1]


def measure(t, message, bank, evidence):
    style = Style(t)
    best = {}
    scores = dict.fromkeys(SYSTEMS, float("inf"))
    lookup = lru_cache(None)(reads)
    packet = write(t, message, bank)
    if packet:
        orig = lookup(packet.text)["base"]
        assert strong(orig) and orig.message == message
        cost = style.price(packet.edits) / BONUS.get(orig.method, 1.0)
        best = dict.fromkeys(SYSTEMS, packet)
        scores = dict.fromkeys(SYSTEMS, cost)

    for method in ("F", "J"):
        for q in extra(t, message, bank, style, method):
            cost = style.price(q.edits) / BONUS.get(method, 1.0)
            for name in (method, "FJ", "search"):
                if cost >= scores[name]:
                    continue
                reading = "base" if name == "search" else name
                if lookup(q.text)[reading] == Found(message, method):
                    scores[name], best[name] = cost, q

    for name in SYSTEMS:
        if name not in best:
            continue
        q = best[name]
        assert q.text == apply(t, q.edits) and words(t) != words(q.text)
        reading = "base" if name == "search" else name
        results = {k: lookup(v)[reading] for k, v in perturbations(q.text)}
        for k in ("copy", "retyped"):
            assert strong(results[k]) and results[k].message == message
        stress = [results["word" + str(i)] for i in range(3)]
        old = lookup(q.text)["base"]
        before = [words(t[e.start:e.end]) for e in q.edits]
        edits = sum(distance(a, words(e.text)) for a, e in zip(before, q.edits))
        evidence[name] = dict(
            method=results["copy"].method,
            width=q.width,
            original=strong(old) and old.message == message,
            changed=q != packet,
            price=style.price(q.edits),
            places=len(q.edits),
            span=sum(map(len, before)),
            distance=edits,
            near=sum(b.start - a.end < 24 for a, b in zip(q.edits, q.edits[1:])),
            costly=sum(e.cost >= 5 for e in q.edits),
            retained=sum(strong(v) and v.message == message for v in stress),
            wrong=sum(strong(v) and v.message != message for v in stress),
        )
    lookup.cache_clear()
    return best


def totals(rows, name):
    selected = [r[name] for r in rows if name in r]
    fields = ("price", "places", "span", "distance", "near", "costly", "retained", "wrong")
    return dict(n=len(selected), modes=Counter(s["method"] for s in selected),
                by_source=Counter(r["source"] for r in rows if name in r),
                new_reader=sum(not s["original"] for s in selected),
                **{f: round(sum(s[f] for s in selected), 4) for f in fields})


def main():
    rows, inputs = [], {}
    for i, src in enumerate(INPUTS):
        path = ROOT / (src + ".jsonl")
        directory = ROOT / ("combine171" + str(i))
        values = path.read_bytes()
        digest = hashlib.sha256()
        for row in map(json.loads, values.splitlines()):
            t, x = row["text"], str(row["id"])
            msg = random.Random(154000 + int(x)).randbytes(4).hex()
            raw = (directory / (x + ".bank")).read_bytes()
            digest.update(raw)
            groups = json.loads(raw)
            bank = prepare(t, [Edit(**e) for v in groups.values() for e in v])
            point = dict(source=src, id=x, words=len(words(t)))
            measure(t, msg, bank, point)
            rows.append(point)
            if len(rows) % 10 == 0:
                print(len(rows), {k: sum(k in r for r in rows) for k in SYSTEMS}, flush=True)
        inputs[src] = dict(texts=hashlib.sha256(values).hexdigest(), banks=digest.hexdigest())
    common = [r for r in rows if "base" in r]
    new = [r for r in rows if "base" not in r]
    assert len(rows) == 78 and all(k in r for r in common for k in SYSTEMS)
    summary = dict(sha256=inputs, n=len(rows),
                   length=[min(r["words"] for r in rows), max(r["words"] for r in rows)],
                   all={k: totals(rows, k) for k in SYSTEMS},
                   common={k: totals(common, k) for k in SYSTEMS},
                   new={k: totals(new, k) for k in SYSTEMS[1:]})
    print(json.dumps(summary, indent=2))
    (HERE / "paired.json").write_text(json.dumps(summary, indent=2) + "\n")
    (HERE / "rows.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))


if __name__ == "__main__":
    main()
