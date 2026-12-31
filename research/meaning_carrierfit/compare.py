import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

from research.meaning_carrierfit.study import collect
from research.meaning_native.blind import perturbations, result
from wassermark.meaning_native import write
from wassermark.meaning_pressure import Style


def run(root):
    old = {x["id"]: x for x in json.load(open("research/meaning_native/shaping.json"))}
    for d, bank in collect(root):
        t, x = d["text"], d["id"]
        m = random.Random(154000 + int(x)).randbytes(4).hex()
        start = time.monotonic()
        q = write(t, m, bank)
        dur = time.monotonic() - start
        if not q:
            continue
        results = {key: result(doc) for key, doc in perturbations(q.text)}
        copy = results["copy"]
        assert copy.get("value") == m and results["retyped"].get("value") == m
        old[x]["new"] = dict(
            cost=Style(t).price(q.edits),
            time=dur,
            changes=len(q.edits),
            width=q.width,
            mode=copy["method"],
            near=sum(b.start - a.end < 24 for a, b in zip(q.edits, q.edits[1:])),
            word=sum(v.get("value") == m for k, v in results.items() if k.startswith("word")),
        )
    for name in ("shaped", "new"):
        a = [r[name] for r in old.values() if name in r]
        print(
            name,
            len(a),
            Counter(r["mode"] for r in a),
            {k: round(sum(s[k] for s in a), 2) for k in ("cost", "changes", "near", "word")},
            median(s["changes"] for s in a),
            median(s["time"] for s in a),
        )
    return list(old.values())


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])), indent=2) + "\n")
