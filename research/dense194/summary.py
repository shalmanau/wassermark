"""Paired readout summaries. The resampling unit is always an article."""

from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import random
from statistics import median, mean


def permutation(changes):
    changes = [abs(x) for x in changes if x]
    dist = Counter({0: 1})
    for x in changes:
        other = Counter()
        for v, n in dist.items():
            other[v + x] += n
            other[v - x] += n
        dist = other
    return dist


def paired(rows):
    by = defaultdict(list)
    for doc, old, new in rows:
        by[doc].append((int(old), int(new)))
    if not by:
        return dict(n=0)
    old = sum(x for _, x, y in rows)
    new = sum(y for _, x, y in rows)
    per_doc = [(sum(y - x for x, y in visits), len(visits)) for visits in by.values()]
    delta = new - old
    dist = permutation(x for x, n in per_doc)
    probability = sum(n for x, n in dist.items() if abs(x) >= abs(delta)) / sum(dist.values())
    rng = random.Random(19400)
    boot = []
    for _ in range(5000):
        sample = rng.choices(per_doc, k=len(per_doc))
        boot.append(sum(x for x, n in sample) / sum(n for x, n in sample))
    boot.sort()
    return dict(
        n=len(rows),
        documents=len(by),
        old=old,
        new=new,
        gain=(new - old) / len(rows),
        gained_docs=sum(x > 0 for x, n in per_doc),
        lost_docs=sum(x < 0 for x, n in per_doc),
        bootstrap95=[boot[125], boot[4874]],
        signflip_p=probability,
    )


def banks(path):
    metrics = json.loads((path / "metrics.json").read_text())
    cards = json.loads((path / "cards.json").read_text())
    loc = Counter((x["doc"], x["start"], x["end"]) for x in cards)
    stats = dict(
        n=len(metrics),
        words=sum(x["words"] for x in metrics),
        variants=len(cards),
        spans=len(loc),
        spans_with_two_or_more=sum(n > 1 for n in loc.values()),
        median_before=median(x["before"] for x in metrics),
        median_after=median(x["after"] for x in metrics),
        median_gain=median(x["delta"] for x in metrics),
        mean_gain=mean(x["delta"] for x in metrics),
        positive=sum(x["delta"] > 1e-8 for x in metrics),
        slow_start_s=metrics[0]["seconds"],
        warm_median_s=median(x["seconds"] for x in metrics[1:]),
        kinds=Counter(x["kind"] for x in cards),
    )
    if "results" in metrics[0]:
        stats["read"] = paired(
            [
                (r["id"], a["ok"], b["ok"])
                for r in metrics
                for a, b in zip(r["results"]["old"], r["results"]["new"])
            ]
        )
    return stats


def evaluate(rows):
    eligible = [r for r in rows if r["common_n"]]
    joint = [r for r in eligible if r["old"]["clean"] == r["new"]["clean"] == "ok"]
    info = {}
    for name, key, group in (
        ("clean", "clean", rows),
        ("common", "common", eligible),
        ("common_joint", "common", joint),
        ("undo", "undo", rows),
    ):
        res = {m: Counter(r[m][key] for r in group) for m in ("old", "new")}
        if key != "undo":
            res["paired"] = paired(
                [(r["id"], r["old"][key] == "ok", r["new"][key] == "ok") for r in group]
            )
        info[name] = res
    return info


def lengths(rows):
    out = {}
    for key in ("short", "long"):
        sample = [r for r in rows if r["setting"] == key]
        item = paired([(r["id"], r["old"] == "ok", r["new"] == "ok") for r in sample])
        if sample:
            item["words"] = [
                min(r["words"] for r in sample),
                median(r["words"] for r in sample),
                max(r["words"] for r in sample),
            ]
        out[key] = item
    return out


def run(root, output):
    sources = {
        "dev": root / "try6",
        "wiki-extra": root / "transfer/wiki-extra",
        "gazeta": root / "transfer/gazeta",
    }
    report = {"banks": {k: banks(v) for k, v in sources.items()}}
    for name, analysis in (("attacks", evaluate), ("lengths", lengths)):
        rows = {
            g: list(map(json.loads, (root / name / (g + ".jsonl")).read_text().splitlines()))
            for g in ("wiki-extra", "gazeta")
        }
        for g, n in (("wiki-extra", 36), ("gazeta", 24)):
            reps = 3 if name == "attacks" else 2
            assert len(rows[g]) == n * reps
            assert len({(r["id"], r.get("trial", r.get("setting"))) for r in rows[g]}) == n * reps
        rows["all"] = rows["wiki-extra"] + rows["gazeta"]
        report[name] = {k: analysis(v) for k, v in rows.items()}
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
