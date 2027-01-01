"""Aggregate exploratory I195 extensions and primary full-budget checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from .coordinate import COHORTS, PROFILES
from .report import load
from .second_report import summarise


def exploration(base):
    out = {}
    for pattern in ("ablate", "transfer", "morph"):
        panel = out[pattern] = {}
        for path in sorted(base.glob(pattern + "-*.json")):
            key = path.stem[len(pattern) + 1 :]
            data = load(path)
            row = panel[key] = data["summary"]
            if pattern in {"transfer", "morph"}:
                records = data["records"]
                assert len(records) == 600
                row["by_block"] = []
                for docs in (records[:360], records[360:]):
                    sent = [x for x in docs if x["ok"]]
                    row["by_block"].append(
                        dict(
                            n=len(docs),
                            sent=len(sent),
                            conditional=round(mean(mean(q["rate"]) for q in sent), 6),
                            rate=round(sum(mean(q["rate"]) for q in sent) / len(docs), 6),
                        )
                    )
    return out


def runs(base):
    rows = {}
    for group in COHORTS:
        for i in range(3):
            for name in PROFILES:
                doc = load(base / f"{group}-{name}-32-1000-{i}-8-0.json")["records"]
                assert len(doc) == 40
                for r in doc:
                    rows.setdefault((group, r["id"], i), {})[name] = r
    assert len(rows) == 600
    scores = {}
    for label, groups in (("reserved", COHORTS[:2]), ("opened", COHORTS[2:]), ("both", COHORTS)):
        docs = [q for (g, _, _), q in rows.items() if g in groups]
        table = scores[label] = {}
        for title in (*PROFILES, "IC", "IG", "ICG"):
            chosen = (
                [next((q[name] for name in title if q[name]["sent"]), q[title[0]]) for q in docs]
                if title != "raw"
                else [q["raw"] for q in docs]
            )
            score = table[title] = summarise(chosen, 8)
            if title not in PROFILES:
                score.pop("original")
            print(
                label,
                title,
                score["sent"],
                score["rate"],
                score["conditional"],
                score["wrong"],
                flush=True,
            )
    return scores


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("base", type=Path)
    a.add_argument("output", type=Path)
    q = a.parse_args()
    q.output.write_text(json.dumps(dict(preliminary=exploration(q.base), full=runs(q.base))) + "\n")
