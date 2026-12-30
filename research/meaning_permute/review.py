"""Draw the S90 review sample before looking at acceptability scores."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from .pilot import dump


def draw(rows):
    by_sentence = defaultdict(list)
    for row in rows:
        if row["doc"].startswith("ru-"):
            by_sentence[row["doc"], row["sentence"]].append(row)
    rng = random.Random(9001)
    sample = []
    for key in rng.sample(list(by_sentence), min(60, len(by_sentence))):
        group = by_sentence[key]
        sample.append(group[0])
        if len(group) > 1:
            sample.append(rng.choice(group[1:]))
    rng.shuffle(sample)
    return sample


def remainder(rows):
    used = {r["id"] for r in draw(rows)}
    groups = defaultdict(list)
    for r in rows:
        if r["doc"].startswith("ru-") and r["id"] not in used:
            groups[r["doc"], r["sentence"]].append(r)
    rng = random.Random(9002)
    keys = list(groups)
    rng.shuffle(keys)
    sample = []
    for key in keys:
        rng.shuffle(groups[key])
        sample.extend(groups[key])
    return sample


def join(sample, grades):
    labels = "".join(grades.read_text().split())
    if len(labels) != len(sample) or set(labels) - set("01234567"):
        raise ValueError(f"Expected {len(sample)} grades, got {len(labels)}")
    records = []
    for row, label in zip(sample, labels, strict=True):
        records.append(dict(id=row["id"], text_sha256=hashlib.sha256(row["to"].encode()).hexdigest(),
                            meaning=bool(int(label) & 4), grammar=bool(int(label) & 2),
                            natural=bool(int(label) & 1)))
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pairs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--grades", type=Path, help="One octal digit per row, 4 meaning + 2 grammar + 1 natural")
    cli.add_argument("--remainder", action="store_true")
    args = cli.parse_args()
    sample = (remainder if args.remainder else draw)(json.loads(args.pairs.read_bytes()))
    if args.grades:
        dump(args.output, join(sample, args.grades))
    else:
        dump(args.output, [{"number":i+1, "original":r["from"], "edited":r["to"]} for i,r in enumerate(sample)])
    print(len(sample))
