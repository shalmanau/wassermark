"""Reproduce the internal S96 pair reviews, retaining only hashes and labels."""
from collections import defaultdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

from research.meaning_permute.pilot import dump


def shape(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["doc"], r["sentence"]].append((r["start"], r["end"]))
    independent = 0
    for intervals in groups.values():
        end = -1
        for a,b in sorted(intervals, key=lambda x: (x[1],x[0])):
            if a >= end:
                independent += 1
                end = b
    return dict(pairs=len(rows), positions=independent, segments=len(groups),
                formal_bits=round(sum(math.log2(1+len(v)) for v in groups.values()), 4))


def counts(rows):
    good = [r for r in rows if r["meaning"] and r["grammar"] and r["natural"]]
    return dict(raw=shape(rows), meaning=sum(r["meaning"] for r in rows),
                grammar=sum(r["grammar"] for r in rows), natural=sum(r["natural"] for r in rows),
                reviewed=shape(good))


def labels(rows, grades):
    random.Random(9601).shuffle(rows)
    text = grades.read_text().strip()
    if text.startswith("["):
        records = json.loads(text)
        if [r["id"] for r in rows] != [r["id"] for r in records]:
            raise ValueError("Unexpected review order")
    else:
        digits = "".join(text.split())
        if len(digits) != len(rows) or set(digits)-set("01234567"):
            raise ValueError(f"Expected {len(rows)} octal digits")
        records = [dict(id=r["id"], text_sha256=hashlib.sha256(r["edited"].encode()).hexdigest(),
                        meaning=bool(int(g) & 4), grammar=bool(int(g) & 2), natural=bool(int(g) & 1))
                   for r,g in zip(rows, digits, strict=True)]
    for row, grade in zip(rows, records, strict=True):
        if hashlib.sha256(row["edited"].encode()).hexdigest() != grade["text_sha256"]:
            raise ValueError("Unexpected edited text")
        row.update(grade)
    return records


def measure(rows, pilot):
    kinds = defaultdict(list)
    for row in rows:
        kinds[row["kind"].removeprefix("construction-").removeprefix("local-")].append(row)
    result = dict(total=counts(rows), documents={}, kinds={})
    result["total"].update(words=sum(doc["words"] for doc in pilot["docs"]),
                            n=sum(doc["n"] for doc in pilot["docs"]))
    for doc in pilot["docs"]:
        result["documents"][doc["id"]] = counts([r for r in rows if r["doc"] == doc["id"]])
    for key, group in sorted(kinds.items()):
        result["kinds"][key] = counts(group)
    result["without_years"] = counts([r for r in rows if "-year-" not in r["kind"]])
    for subset in ("total", "without_years"):
        for review in ("raw","reviewed"):
            metrics = result[subset][review]
            metrics["positions_per_100"] = round(metrics["positions"]*100/result["total"]["words"],4)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "pairs", "grades", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--save-labels", type=Path)
    args = cli.parse_args()
    data = args.pairs.read_bytes()
    pilot = json.loads(args.pilot.read_bytes())
    if hashlib.sha256(data).hexdigest() != pilot["pairs_sha256"]:
        raise ValueError("Unexpected proposal set")
    rows = json.loads(data)
    marks = labels(rows, args.grades)
    if args.save_labels:
        dump(args.save_labels, marks)
    result = measure(rows, pilot)
    dump(args.output, result)
    print(result["total"], result["without_years"]["reviewed"])
