"""Reconcile the baseline with archived development records. Review marginal wins."""

import json
import random

from .paired import INPUTS, ROOT, HERE, measure, prepare, Edit


def check():
    rows = [json.loads(v) for v in (HERE / "rows.jsonl").read_text().splitlines()]
    saved = {(r["source"], r["id"]): r for r in rows}
    assert len(rows) == len(saved) == 78
    n, changed = 0, []
    for i, src in enumerate(INPUTS):
        directory = ROOT / ("combine171" + str(i))
        for doc in map(json.loads, (ROOT / (src + ".jsonl")).read_bytes().splitlines()):
            t, x = doc["text"], str(doc["id"])
            row = saved[src, x]
            record = json.loads((directory / (x + ".record")).read_bytes())
            base = record["trials"]["raw0"]
            assert ("base" in row) == base["ok"], x
            n += 1
            if base["ok"]:
                archived = (base["changes"], base["width"], base["reading"]["copy"]["method"])
                replay = tuple(row["base"][k] for k in ("places", "width", "method"))
                if archived != replay:
                    changed.append(x)
            if "base" in row or not any(k in row for k in ("F", "J", "FJ")):
                continue
            msg = random.Random(154000 + int(x)).randbytes(4).hex()
            groups = json.loads((directory / (x + ".bank")).read_bytes())
            bank = prepare(t, [Edit(**e) for v in groups.values() for e in v])
            point = {}
            best = measure(t, msg, bank, point)
            assert all(row[k] == point[k] for k in best)
            print(src, x, "new")
            seen = set()
            for packet in best.values():
                for e in packet.edits:
                    if e in seen:
                        continue
                    seen.add(e)
                    a, b = e.start, e.end
                    print(e.kind, e.cost, t[max(0,a-73):a].replace("\n"," "),
                          "[" + t[a:b] + " → " + e.text + "]", t[b:b+73].replace("\n"," "))
    print("S170 archive success/failure agreement", n)
    print("Changed edit count, width or method", changed)


if __name__ == "__main__":
    check()
