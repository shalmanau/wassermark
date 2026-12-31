"""Diagnostic 12 word substitutions per article as in S158, with the full reader."""

from collections import Counter
import json
import random

from wassermark.meaning_text import WORD_RE
from .paired import INPUTS, ROOT, SYSTEMS, HERE, measure, prepare, Edit
from .probe import reads, strong


def perturb(marked, did):
    rng = random.Random(158004 + int(did))
    ws = list(WORD_RE.finditer(marked))
    indices = [k for k, m in enumerate(ws) if len(m[0]) > 3 and m[0].isalpha()]
    for q in rng.sample(indices, 12):
        other = rng.choice([k for k in indices if ws[k][0].lower() != ws[q][0].lower()])
        a, b = ws[q].span()
        yield marked[:a] + ws[other][0] + marked[b:]


def run():
    rows = [json.loads(v) for v in (HERE / "rows.jsonl").read_text().splitlines()]
    saved = {(r["source"], r["id"]): r for r in rows}
    totals = {k: Counter(clean=0, size=0, exact=0, wrong=0, common_size=0,
                         common_exact=0, common_wrong=0) for k in SYSTEMS}
    for i, src in enumerate(INPUTS):
        directory = ROOT / ("combine171" + str(i))
        for doc in map(json.loads, (ROOT / (src + ".jsonl")).read_bytes().splitlines()):
            t, x = doc["text"], str(doc["id"])
            row = saved[src, x]
            clean = reads(t)
            for k in SYSTEMS:
                totals[k]["clean"] += int(strong(clean["base" if k == "search" else k]))
            if "FJ" not in row:
                assert all(k not in row for k in SYSTEMS)
                continue
            msg = random.Random(154000 + int(x)).randbytes(4).hex()
            groups = json.loads((directory / (x + ".bank")).read_bytes())
            bank = prepare(t, [Edit(**e) for v in groups.values() for e in v])
            point = {}
            best = measure(t, msg, bank, point)
            assert all(row[k] == point[k] for k in best)
            examined = {}
            for name, packet in best.items():
                if packet.text not in examined:
                    examined[packet.text] = [reads(test) for test in perturb(packet.text, x)]
                reader = "base" if name == "search" else name
                values = [v[reader] for v in examined[packet.text]]
                fields = dict(size=len(values), exact=sum(strong(v) and v.message == msg for v in values),
                              wrong=sum(strong(v) and v.message != msg for v in values))
                totals[name].update(fields)
                if "base" in row:
                    totals[name].update({"common_" + k: v for k, v in fields.items()})
        print(src, totals, flush=True)
    (HERE / "sensitivity.json").write_text(json.dumps(totals, indent=2) + "\n")


if __name__ == "__main__":
    run()
