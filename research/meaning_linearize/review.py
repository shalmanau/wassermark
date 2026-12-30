"""Shuffle probes without exposing models, source of the proposal or scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from .train import dump


def read(pairs, pilot):
    raw = pairs.read_bytes()
    if sha256(raw).hexdigest() != json.loads(pilot.read_bytes())["pairs_sha256"]:
        raise ValueError("Unexpected proposals")
    return json.loads(raw)


def sample(rows):
    order = list(range(len(rows)))
    random.Random(11601).shuffle(order)
    if len(order) > 450:
        best = sorted(order[300:], key=lambda j: rows[j]["cost"])[:150]
        primary = set(order[:300] + best)
        order = [i for i in order if i in primary] + [i for i in order if i not in primary]
    return order


def inherited(rows, files):
    ledger = {}
    for path in files:
        for record in json.loads(path.read_bytes()):
            key = record["id"]
            if key in ledger and ledger[key] != record:
                raise ValueError("Two grades for the same row")
            ledger[key] = record
    result = {}
    for i, row in enumerate(rows):
        if row["id"] in ledger:
            grade = ledger[row["id"]]
            if grade["text_sha256"] != sha256(row["to"].encode()).hexdigest():
                raise ValueError("Mismatched sentence")
            result[i] = grade
    return result


def decode(rows, order, path):
    supplied = path.read_text().strip()
    if supplied.startswith("["):
        records = json.loads(supplied)
    else:
        data = "".join(supplied.split())
        if len(data) != len(order) or set(data)-set("01234567"):
            raise ValueError(f"Expected {len(order)} octal labels")
        records = []
        for i, code in zip(order, data, strict=True):
            r = rows[i]
            records.append(dict(id=r["id"], text_sha256=sha256(r["to"].encode()).hexdigest(),
                                meaning=bool(int(code)&4), grammar=bool(int(code)&2), natural=bool(int(code)&1)))
    grades = {}
    for i, r in zip(order, records, strict=True):
        if r["id"] != rows[i]["id"] or sha256(rows[i]["to"].encode()).hexdigest() != r["text_sha256"]:
            raise ValueError("Unexpected grade or review order")
        grades[i] = r
    return grades


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "pairs", "blind"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--prior", type=Path, action="append", default=[])
    cli.add_argument("--grades", type=Path)
    cli.add_argument("--output", type=Path)
    opt = cli.parse_args()
    rows = read(opt.pairs, opt.pilot)
    known = inherited(rows, opt.prior)
    order = sample(rows)
    new = [i for i in order if i not in known]
    dump(opt.blind, [dict(number=j+1, original=rows[i]["from"], edited=rows[i]["to"])
                     for j,i in enumerate(new)])
    print("total", len(rows), "known", len(known), "read", len(new))
    if opt.grades:
        known.update(decode(rows, new, opt.grades))
        if opt.output:
            dump(opt.output, [known[i] for i in order])
