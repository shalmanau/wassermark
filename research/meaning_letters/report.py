"""One comparison per independent article. raw0 means four lowercase letters."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from research.meaning_native.outcomes import compare, fraction, reviewed
from research.meaning_native.panels import lines, emit


def fractionate(rows, key):
    trials = {row["id"]: row["trials"][key] for row in rows}
    good = [item for item in trials.values() if item["ok"]]
    reads = [item["reading"] for item in good]
    corruptions = [r[k] for r in reads for k in ("word0", "word1", "word2") if k in r]
    times = [r["copy"]["seconds"] * 1000 for r in reads]
    return dict(
        sent=fraction(len(good), len(rows)),
        refused=sum("reading" not in t for t in trials.values()),
        wrong=sum(t.get("reading", {}).get("copy", {}).get("wrong", False) for t in trials.values()),
        retyped=sum(r["retyped"]["exact"] for r in reads),
        incorrect_retyped=sum(r["retyped"]["wrong"] for r in reads),
        edits=sum(t["changes"] for t in good),
        median_edits=median(t["changes"] for t in good) if good else None,
        projections=Counter(r["copy"]["method"] for r in reads),
        total_cost=round(sum(t["cost"] for t in good), 3),
        stress=fraction(sum(r["exact"] for r in corruptions), len(corruptions)),
        stress_wrong=sum(r["wrong"] for r in corruptions),
        read_ms=median(times) if times else None,
    )


def metrics(rows, peer, panels=None):
    assert len(rows) == len(peer) == len({row["id"] for row in rows})
    a, b = [{r["id"]: r["trials"]["raw0"] for r in values} for values in (rows, peer)]
    shared = [i for i in a if a[i]["ok"] and b[i]["ok"]]
    out = dict(
        n=len(rows),
        primary="raw0 = four pseudorandom lowercase ASCII letters",
        local={key: fractionate(rows, key) for key in rows[0]["trials"]},
        previous={key: fractionate(peer, key) for key in peer[0]["trials"]},
        paired=compare({i: t["ok"] for i, t in a.items()}, {i: t["ok"] for i, t in b.items()}),
        shared=dict(
            n=len(shared), edits=[sum(s[i]["changes"] for i in shared) for s in (a, b)]
        ),
        compact=[
            [i, a[i]["changes"], b[i]["changes"], a[i]["ok"], b[i]["ok"]] for i in a
        ],
    )
    if all(r["proposals"] is not None for r in rows):
        elapsed = [r["proposals"] + r["prepare"] + r["trials"]["raw0"]["seconds"] for r in rows]
        out["writer_sec"] = {"first": elapsed[0], "median_later": median(elapsed[1:])}
    if panels:
        reviewed(rows, [{"id": i, "clean": t["ok"]} for i, t in b.items()], panels, out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for s in ("local", "previous", "output"):
        p.add_argument(s, type=Path)
    p.add_argument("--panels", type=Path)
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    pairs = (args.local, args.previous)
    if args.development:
        groups = [[lines(Path(str(d) + str(i)) / "metrics.jsonl") for i in range(4)] for d in pairs]
        report = {
            "development": metrics(*[sum(group[:3], []) for group in groups]),
            "reused": metrics(*[group[3] for group in groups]),
        }
    else:
        report = metrics(*[lines(d / "metrics.jsonl") for d in pairs], panels=args.panels)
    emit(args.output, report)
