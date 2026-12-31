"""Generate the randomised development sheet. Never train on its labels."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
from wassermark.meaning_substitute import _options, _context, _risk, _load, _safe
from .context import read


def proposal_rows(articles, bank, g, unrated=False):
    for line in articles.read_text().splitlines():
        d = json.loads(line)
        for o in _options(d["text"], bank, g, unrated=unrated):
            yield d["id"], o, _context(bank, o), None


def disjoint(data):
    last = -1
    n = 0
    for o in sorted(data, key=lambda x: x.end):
        if o.start >= last:
            n += 1
            last = o.end
    return n


def review(data, bank, g, ids, model="fast"):
    for idx, (doc, o, c, s) in enumerate(data):
        safe = _safe(o, g)
        prob = _risk(bank, g, o, c, s if model == "t5" else None)
        yield dict(id=doc, idx=idx, o=o, p=prob, safe=safe)


def stats(rows, ids, mask=True):
    for cutoff in (0, 0.5, 0.75, 0.80, 0.85, 0.88, 0.90, 0.925, 0.95, 0.975, 0.985):
        group = defaultdict(list)
        for r in rows:
            if r["p"] >= cutoff and (r["safe"] or not mask):
                group[r["id"]].append(r["o"])
        z = [disjoint(group[d]) for d in ids]
        print(
            cutoff,
            sum(map(len, group.values())),
            round(np.mean(z), 2),
            min(z),
            max(z),
            z,
            flush=True,
        )


def sheet(rows, threshold, folder, seed):
    pool = [r for r in rows if r["p"] >= threshold and r["safe"]]
    random.Random(seed).shuffle(pool)
    with (folder / "sheet.txt").open("w", encoding="utf-8") as f:
        for i, r in enumerate(pool):
            o = r["o"]
            print(i, " ".join(o.left), f"{o.old}→{o.new}", " ".join(o.right), file=f)
    op_list = [(r["id"], r["o"].start, r["o"].old, r["o"].new) for r in pool]
    print(
        "sheet",
        len(pool),
        sha256(json.dumps(op_list, ensure_ascii=False).encode()).hexdigest(),
    )
    with (folder / "review.jsonl").open("w", encoding="utf-8") as f:
        for r in pool:
            print(json.dumps({**r, "o": asdict(r["o"])}, ensure_ascii=False), file=f)


def main():
    from wassermark.meaning_graph import Graph

    cli = argparse.ArgumentParser()
    for arg in ("graph", "asset", "articles", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--unrated", action="store_true")
    cli.add_argument("--t5", type=Path)
    cli.add_argument("--threshold", type=float, default=0.80)
    cli.add_argument("--seed", type=int, default=15404)
    args = cli.parse_args()
    bank = _load(args.asset)
    graph = Graph(args.graph)
    ids = [json.loads(line)["id"] for line in args.articles.read_text().splitlines()]
    data = (
        read(args.t5)
        if args.t5
        else proposal_rows(args.articles, bank, graph, args.unrated)
    )
    rows = list(review(data, bank, graph, ids, "t5" if args.t5 else "fast"))
    stats(rows, ids)
    sheet(rows, args.threshold, args.output, args.seed)


if __name__ == "__main__":
    main()
