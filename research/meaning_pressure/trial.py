"""Use identical local development proposal sets for both selectors."""

from collections import Counter
import json
from pathlib import Path
import random
import statistics
import sys
import time
import wassermark.meaning_native as native
from wassermark.meaning_text import Edit
from wassermark.meaning_pressure import Style
from wassermark.meaning_bag import read


def compare(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    stats = []
    for source, cached in [("dev", "v4"), ("wiki-extra", "wiki-a"), ("gazeta", "news-a")]:
        for row in map(json.loads, (root / (source + ".jsonl")).open()):
            t = row["text"]
            did = row["id"]
            m = random.Random(154000 + int(did)).randbytes(4).hex()
            data = json.loads((root / cached / (did + ".bank")).read_bytes())
            bank = native.prepare(t, [Edit(**e) for v in data.values() for e in v])
            point = {"id": did, "category": source}
            for setting in ("before", "after"):
                style = Style(t)
                a = time.monotonic()
                q = native.write(t, m, bank, reprice=setting == "after")
                b = time.monotonic()
                if not q:
                    continue
                fs = Counter(style.effect(e) for e in q.edits)
                fs.pop(None, None)
                out = dict(
                    cost=style.price(q.edits),
                    time=b - a,
                    count=len(q.edits),
                    harsh=sum(e.cost >= 5 for e in q.edits),
                    repeat=sum(max(0, n - 2) for n in fs.values()),
                    close=sum(b.start - a.end < 24 for a, b in zip(q.edits, q.edits[1:])),
                    method=read(q.text).method,
                )
                point[setting] = out
                (dest / (did + "." + setting)).write_text(
                    json.dumps(
                        [
                            t[max(e.start - 20, 0) : e.start]
                            + "["
                            + t[e.start : e.end]
                            + " → "
                            + e.text
                            + "]"
                            + t[e.end : e.end + 23]
                            for e in q.edits
                        ],
                        ensure_ascii=False,
                    )
                )
            stats.append(point)
    (dest / "metrics.json").write_text(json.dumps(stats))
    for k in ["before", "after"]:
        rows = [r[k] for r in stats if k in r]
        print(
            k,
            len(rows),
            {
                name: round(sum(r[name] for r in rows), 2)
                for name in ["cost", "count", "repeat", "close", "harsh", "time"]
            },
            round(statistics.median(r["time"] for r in rows), 4),
            Counter(r["method"] for r in rows),
        )


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:3]))
