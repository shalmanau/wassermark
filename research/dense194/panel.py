"""Generate shuffled A/B windows. The direction key is written separately."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from .baselines import dataset


def draw(data, cards, rng, limit):
    docs = dict(dataset(data))
    examples = json.loads((cards / "cards.json").read_text())
    rng.shuffle(examples)
    seen = set()
    for x in examples:
        identity = (x["doc"], x["start"])
        if identity in seen:
            continue
        d = docs[x["doc"]]
        a, b = x["start"], x["end"]
        assert d[a:b] == x["old"]
        # Never change context when swapping sides.
        start = max(0, a - 120)
        stop = min(len(d), b + 120)
        if start:
            start = d.find(" ", start, a) + 1 or start
        if stop < len(d):
            stop = max(b, d.rfind(" ", b, stop))
        left, right = d[start:a], d[b:stop]
        sides = [left + "‹" + v + "›" + right for v in (x["old"], x["text"])]
        new = "B"
        if rng.randrange(2):
            new = "A"
            sides.reverse()
        yield sides, dict(source=data.stem, doc=x["doc"], kind=x["kind"], start=a, end=b, new=new)
        seen.add(identity)
        if len(seen) >= limit:
            return


def run(folder, root, out, size=30, seed=19400, holdout=False):
    rng = random.Random(seed)
    rows = []
    for group in ("holdout",) if holdout else ("wiki-extra", "gazeta"):
        rows.extend(draw(folder / (group + ".jsonl"), root / group, rng, size))
    rng.shuffle(rows)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "blind.jsonl").open("w") as public, (out / "key.jsonl").open("w") as key:
        for i, ((a, b), record) in enumerate(rows):
            j = f"P{i+1:03}"
            line = json.dumps(dict(id=j, A=a, B=b), ensure_ascii=False)
            print(line, file=public)
            print(
                json.dumps(
                    dict(id=j, sha=sha256(line.encode()).hexdigest(), **record), ensure_ascii=False
                ),
                file=key,
            )
    print("pairs", len(rows), "sha256", sha256((out / "blind.jsonl").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("folder", "root", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--size", type=int, default=30)
    p.add_argument("--seed", type=int, default=19400)
    p.add_argument("--holdout", action="store_true")
    run(**vars(p.parse_args()))
