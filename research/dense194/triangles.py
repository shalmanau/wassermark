"""Upper diagnostic of corpus triangles exposing low-trust direct edges."""

from collections import defaultdict, Counter
from pathlib import Path
import json
import sys

from wassermark import meaning_substitute as sub
from wassermark.meaning_native import _resources, _span_key, prepare, safe_bank
from wassermark.meaning_text import Edit
from .baselines import dataset


def run(folder, inp, base, out):
    bank = sub._load(folder)
    graph = _resources(folder).graph
    neighbors = defaultdict(set)
    for families in (bank.lex, bank.phrase):
        for edges in families.values():
            for e in edges:
                if e.trust >= 1.69 and e.count >= 3:
                    neighbors[" ".join(e.old)].add(e.new)
    log = Counter()
    locations = set()
    with out.open("w") as stream:
        for doc, text in dataset(inp):
            before = [Edit(**x) for x in json.loads((base / (doc + ".json")).read_text())["bank"]]
            known = {_span_key(text, x) for x in before}
            rows = {}
            for op in sub._options(text, bank, graph, floor=0.3):
                if op.edge.trust >= 1.69:
                    continue
                a, b = sub._key(op)
                via = sorted(neighbors[a] & neighbors[b])
                if not via or not sub._safe(op, graph) or not sub._guard(op, graph):
                    continue
                e = Edit(op.start, op.end, op.new, 1.8, "substitute")
                key = _span_key(text, e)
                if key in known:
                    continue
                risk = sub._risk(bank, graph, op, sub._context(bank, op))
                rows[key] = (e, a, b, via, risk)
            for x in safe_bank(text, prepare(text, [r[0] for r in rows.values()], compose=False)):
                _, a, b, via, risk = rows[_span_key(text, x)]
                log[(a, b)] += 1
                locations.add((doc, x.start))
                window = (
                    text[max(0, x.start - 40) : x.start]
                    + "["
                    + text[x.start : x.end]
                    + " → "
                    + x.text
                    + "]"
                    + text[x.end : x.end + 35]
                )
                print(json.dumps([doc, via, risk, window], ensure_ascii=False), file=stream)
    print(sum(log.values()), len(locations), log.most_common(24))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
