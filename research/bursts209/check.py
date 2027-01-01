"""Replay bursts on frozen local model outputs or on plain unmarked prose."""

from collections import Counter
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from wassermark.meaning_burst import read, extra
from wassermark.meaning_channel import recover, Found
from research.holdout198.nulltest import eligible, label, score


def status(f, m):
    if not isinstance(f, Found) or f.tentative:
        return "miss"
    return "ok" if f.message == m else "wrong"


def local(probe, translations):
    from research.stress198.protocol import packets, CHANNELS, digest
    from research.stress198.review import load_outputs, replacements, assemble

    out = load_outputs(translations)
    report = []
    for r in packets(probe / "study"):
        if r.clean != "ok" or r.writer != "new":
            continue
        for ch in CHANNELS:
            t = assemble(r.text, replacements(r, "local", ch, out))
            a, b = recover(t), read(t)
            v = dict(
                writer=r.writer,
                index=r.index,
                channel=ch,
                mode=r.mode,
                sha=digest(t),
                old=status(a, r.payload()),
                new=status(b, r.payload()),
            )
            report.append(v)
    for ch in CHANNELS:
        print(ch, Counter((v["old"], v["new"]) for v in report if v["channel"] == ch))
    return report


def ordinary(root, dump):
    ids = {json.loads(r)["id"] for r in (root / "test.jsonl").read_text().splitlines()}
    prev = [json.loads(r) for r in (root / "negative.jsonl").read_text().splitlines()]
    rows = []
    for i, (did, n, t) in enumerate(eligible(dump, ids, 20000, 10000)):
        row = prev[i]
        assert row["id"] == did and row["n"] == n
        old = row["new"]
        tick = perf_counter()
        if old == "empty" or old.startswith("weak-"):
            new = label(extra(t))
            if new == "empty":
                new = old
        else:
            new = old
        rows.append(
            dict(id=did, n=n, old=old, new=new, ms=(perf_counter() - tick) * 1000)
        )
        if i % 1000 == 0:
            print(i, flush=True)
    assert len(rows) == len(prev)
    report = {}
    for k, s in [("main", rows[:20000]), ("long", [r for r in rows if r["n"] == 1000])]:
        report[k] = dict(
            old=score(s, "old"),
            new=score(s, "new"),
            overhead_ms=median(v["ms"] for v in s),
            added=[[v["id"], v["old"], v["new"]] for v in s if v["new"] != v["old"]],
        )
        print(k, report[k]["new"]["confirmed"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["local", "ordinary"])
    for k in ("probe", "data", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    res = (local if a.kind == "local" else ordinary)(a.probe, a.data)
    a.dest.write_text(json.dumps(res, indent=2) + "\n")
