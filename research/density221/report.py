"""Reproduce the main and supporting counters without models."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def report(data, protected, routed):
    print("articles", len(protected))
    info = {}
    for n in (1000, 750, 500):
        rows = [row for row in data if row["n"] == n]
        info[n] = {}
        for name in ("base", "extra"):
            for k in ("8", "16"):
                sub = [r[name][k] for r in rows]
                count = sum(r["count"] for r in sub)
                limit = 1 << int(k)
                fields = dict(
                    sent=sum(r["present"] for r in sub),
                    full=sum(r["count"] == limit for r in sub),
                    count=count,
                    rate=round(count / (len(sub) * limit), 5),
                    control=sum(r["original"] is not None for r in sub),
                    edits=[r["edits"] for r in sub if r["present"]],
                )
                info[n][name + k] = fields
        info[n]["raw"] = [
            sum(r["present"] for r in col)
            for col in zip(*(v["extra"]["raw"] for v in rows), strict=True)
        ]
        info[n]["complete16"] = sum(
            r["extra"]["raw"][1].get("reachable") == 65536 for r in rows
        )
        print(n, info[n])
    assert (
        [r["index"] for r in protected]
        == [r["index"] for r in data if r["n"] == 1000]
        == [r["index"] for r in routed]
    )
    for g in (0, 8):
        pts = [r["g" + str(g)] for r in protected if r["g" + str(g)]]
        print(
            "extra deletion",
            g,
            len(pts),
            sum(r["reparsed"] for r in pts),
            sum(r["changed_boundaries"] for r in pts),
            sum(r["orig" + str(g)] is not None for r in protected),
        )
    for w, j in [("8", 0), ("16", 0), ("16", 1)]:
        pts = [r["widths"][w]["tests"][j] for r in routed]
        assert len({r["guard"] for r in pts}) == 1
        print(
            "S219",
            w,
            pts[0]["guard"],
            sum(r["present"] for r in pts),
            sum(r["reachable"] == 1 << (int(w) - r["guard"]) for r in pts),
        )
    print("median calls", median(r["calls"] for r in routed))
    return info


if __name__ == "__main__":
    report(
        *(
            json.loads((ROOT / path).read_bytes())
            for path in (
                "density221/confirm.json",
                "checked222/fresh.json",
                "boundary219/fresh.json",
            )
        )
    )
