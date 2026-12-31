"""Paired comparison of the four binary data frame representations in S166."""

import json
import random
import sys
import time
from pathlib import Path
from statistics import median

from wassermark.meaning_native import prepare, write
from wassermark.meaning_pressure import Style
from wassermark.meaning_text import Edit

from .blind import perturbations, result


def run(root):
    out = []
    for src, directory in [("dev", "v6"), ("wiki-extra", "wiki-b"), ("gazeta", "news-b")]:
        for d in map(json.loads, (root / (src + ".jsonl")).open()):
            t, x = d["text"], d["id"]
            m = random.Random(154000 + int(x)).randbytes(4).hex()
            groups = json.loads((root / directory / (x + ".bank")).read_bytes())
            bank = prepare(t, [Edit(**e) for v in groups.values() for e in v])
            point = dict(id=x, source=src)
            for name in ["baseline", "shaped"]:
                start = time.monotonic()
                q = write(t, m, bank, flexible=name == "shaped")
                dur = time.monotonic() - start
                if not q:
                    continue
                results = {key: result(doc) for key, doc in perturbations(q.text)}
                copy = results["copy"]
                assert copy.get("value") == m and results["retyped"].get("value") == m
                point[name] = dict(
                    cost=Style(t).price(q.edits),
                    time=dur,
                    changes=len(q.edits),
                    width=q.width,
                    mode=copy["method"],
                    near=sum(b.start - a.end < 24 for a, b in zip(q.edits, q.edits[1:])),
                    word=sum(
                        v.get("value") == m for k, v in results.items() if k.startswith("word")
                    ),
                )
            out.append(point)
        print(
            src,
            sum("baseline" in r for r in out if r["source"] == src),
            sum("shaped" in r for r in out if r["source"] == src),
            flush=True,
        )
    for name in ("baseline", "shaped"):
        a = [r[name] for r in out if "baseline" in r and "shaped" in r]
        print(
            name,
            len(a),
            {k: round(sum(s[k] for s in a), 2) for k in ("cost", "changes", "near", "word")},
            median(s["time"] for s in a),
        )
    return out


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])), indent=2) + "\n")
