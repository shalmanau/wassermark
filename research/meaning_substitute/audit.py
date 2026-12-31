"""Audit syntactically screened options, including the trust-free ablation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from wassermark.meaning_substitute import (
    _guard,
    _compatible,
    _context,
    _load,
    _options,
    _risk,
    _safe,
)
from .fit import ratings
from .review import disjoint, sheet


def match(r):
    o = r["o"]
    return r["id"], o.start, o.old, o.new


def rows_for(docs, bank, g, unrated=False, cut=0.75, original_pool=False):
    for d in docs:
        for i, o in enumerate(_options(d["text"], bank, g, unrated=unrated, floor=cut)):
            if not _safe(o, g):
                continue
            c = _context(bank, o)
            p = _risk(bank, g, o, c, unrated=unrated)
            yield dict(
                id=d["id"],
                idx=i,
                o=o,
                p=p,
                safe=_guard(o, g)
                if original_pool
                else _compatible(bank, o, g, unrated),
            )


def summary(rows, all_ids):
    for cutoff in (0.50, 0.65, 0.70, 0.75, 0.80, 0.85, 0.875, 0.90, 0.925, 0.95, 0.975):
        groups = defaultdict(list)
        count = 0
        for r in rows:
            if r["p"] >= cutoff:
                count += 1
                if r["safe"]:
                    groups[r["id"]].append(r["o"])
        lengths = [disjoint(groups[d]) for d in all_ids]
        print(
            cutoff,
            count,
            sum(map(len, groups.values())),
            round(float(np.mean(lengths)), 2),
            min(lengths),
            max(lengths),
            lengths,
            flush=True,
        )


def previous(folder, ratings_file):
    labels = ratings(Path(__file__).with_name(ratings_file))
    result = {}
    lines = (folder / "review.jsonl").read_text().splitlines()
    assert len(labels) == len(lines)
    for line, y in zip(lines, labels, strict=True):
        row = json.loads(line)
        o = row["o"]
        result[row["id"], o["start"], o["old"], o["new"]] = int(y)
    expected = {
        "development.tsv": "1e8699aeb8684e89b5053466d9d367b00a067e78e0b64265411a37dcc4dda09c",
        "audit.tsv": "a433c2cafc112790e6e58fb6dd40c0451ef4966c595fbe0a2da3aa4eed3c920d",
        "blind.tsv": "74faf1c5fb97f9f03c366e9202d2a08e65dde56600007d9a02995dfdc03ce7af",
    }
    digest = sha256(json.dumps(list(result), ensure_ascii=False).encode()).hexdigest()
    if digest != expected[ratings_file]:
        raise ValueError(f"Unexpected review order for {ratings_file} {digest}")
    return result


def scored(rows, ids, grades):
    for cutoff in (0.65, 0.7, 0.75, 0.8, 0.825, 0.85, 0.875, 0.9, 0.925, 0.95, 0.975):
        pool = [r for r in rows if r["safe"] and r["p"] >= cutoff]
        labels = Counter(grades.get(match(r), -1) for r in pool)
        groups = defaultdict(list)
        for r in pool:
            groups[r["id"]].append(r["o"])
        density = [disjoint(groups[d]) for d in ids]
        print(
            cutoff,
            len(pool),
            dict(sorted(labels.items())),
            round(float(np.mean(density)), 2),
            min(density),
            max(density),
        )


def main():
    from wassermark.meaning_graph import Graph

    cli = argparse.ArgumentParser()
    for name in ("graph", "asset", "articles", "output", "prev"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--unrated", action="store_true")
    cli.add_argument("--original-pool", action="store_true")
    cli.add_argument("--threshold", type=float, default=0.70)
    cli.add_argument("--seed", type=int, default=15407)
    cli.add_argument("--grades", type=str)
    cli.add_argument("--also", action="append", default=[])
    args = cli.parse_args()
    graph = Graph(args.graph)
    bank = _load(args.asset)
    docs = list(map(json.loads, args.articles.read_text().splitlines()))
    ids = [d["id"] for d in docs]
    rows = list(
        rows_for(docs, bank, graph, args.unrated, original_pool=args.original_pool)
    )
    summary(rows, ids)
    grades = previous(args.prev, "development.tsv")
    for spec in args.also:
        folder, label = spec.rsplit(":", 1)
        grades.update(previous(Path(folder), label))
    fresh = [r for r in rows if match(r) not in grades]
    if args.grades:
        grades.update(previous(args.output, args.grades))
    else:
        sheet(fresh, args.threshold, args.output, args.seed)
    scored(rows, ids, grades)
    for r in rows:
        if r["safe"] and r["p"] >= args.threshold and grades.get(match(r)) == 0:
            o = r["o"]
            print(
                "risk",
                round(r["p"], 4),
                " ".join(o.left),
                o.old + "→" + o.new,
                " ".join(o.right),
            )


if __name__ == "__main__":
    main()
