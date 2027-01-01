"""Attribute refusals to individual filters without exposing private text."""

import json
from pathlib import Path
import argparse
from math import log2
from research.mixtures212.probe import article
from research.landmark214.graph import Multi, available, local_boundary
from research.landmark214.check import draw
from research.landmark214.observation import table
from research.mixtures212.voices import entries
from .code import legal


def diagnose(doc, F, trial):
    reader = Multi(F, 9, "cycle")
    rows = available(doc, reader)
    info = {}
    for bits in (8, 16):
        filtered = legal(doc, rows, bits + 8)
        bad = []
        observation = trial["extra"][str(bits)]
        for i, ((vs, gap, last), raw, group) in enumerate(
            zip(entries(doc), rows, filtered, strict=True)
        ):
            if group:
                continue
            if not any(
                all(local_boundary(v[key], gap, last) for key in ("text", "after"))
                for v in vs
            ):
                reason = "local_boundary"
            elif not raw:
                reason = "undefined"
            elif all(v.drift % (1 << (bits + 8)) != 0 for v in raw):
                reason = "drift"
            else:
                reason = "cross_boundary"
            bad.append(dict(index=i, cause=reason))
        assert not bad or observation["count"] == 0
        assert observation["payload"] == draw(doc, bits)
        info[str(bits)] = dict(
            blocked=bad,
            outcome="sent"
            if observation["present"]
            else "blocked"
            if bad
            else "capacity",
            log_forms=None
            if bad
            else sum(log2(len({v.original for v in group})) for group in filtered),
            reachable=observation["count"],
        )
    return dict(id=doc["id"], index=doc["index"], summary=info)


def run(root, analysis, out):
    info = []
    for r in json.loads(analysis.read_bytes()):
        if r["n"] != 1000:
            continue
        i = r["index"]
        doc = article(root, i)
        F = table([doc], [root / f"{i}.jsonl"]).__getitem__
        report = diagnose(doc, F, r)
        info.append(report)
        print(
            i,
            [
                (v["outcome"], v["reachable"], [b["cause"] for b in v["blocked"]])
                for v in report["summary"].values()
            ],
        )
    out.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "analysis", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
