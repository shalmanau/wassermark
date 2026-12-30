"""Deterministic blind sampling and review of S103 alternatives, including ablations."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from research.meaning_constructions.review import shape
from .census import dump

STAGES = ("frequency", "similar", "supported", "strict")


def member(row, stage):
    if stage == "frequency":
        return row["baseline"]
    return row["audit"][stage]


def sampling(rows, cap):
    randomizer = random.Random(10302)
    registry = {}
    chosen = set()
    for stage in STAGES:
        candidates = [i for i, row in enumerate(rows) if member(row, stage)]
        sample = candidates if stage == "strict" or len(candidates) <= cap else randomizer.sample(candidates, cap)
        registry[stage] = sample
        chosen.update(sample)
    order = sorted(chosen)
    randomizer.shuffle(order)
    return order, registry


def accept(grade):
    return grade["meaning"] and grade["grammar"] and grade["natural"]


def measure(rows, indexes, grades, words, stage):
    candidates = [row for row in rows if member(row, stage)]
    actual = [rows[i] for i in indexes]
    good = [rows[i] for i in indexes if accept(grades[i])]
    summary = shape(candidates)
    summary.update(positions_per_100=round(summary["positions"]*100/words, 4))
    details = {}
    for key in ("all", "multi", "single"):
        filtered = [i for i in indexes if key == "all" or rows[i]["multi"] == (key == "multi")]
        outcome = [grades[i] for i in filtered]
        details[key] = dict(n=len(outcome), accepted=sum(map(accept, outcome)),
                            meaning=sum(r["meaning"] for r in outcome), grammar=sum(r["grammar"] for r in outcome),
                            natural=sum(r["natural"] for r in outcome))
    info = dict(raw=summary, judged=details, complete=len(actual) == len(candidates))
    if info["complete"]:
        info["reviewed"] = shape(good)
        info["reviewed"]["positions_per_100"] = round(info["reviewed"]["positions"]*100/words, 4)
    return info


def report(rows, pilot, registry, grades):
    words = sum(doc["words"] for doc in pilot["docs"])
    main = {stage: measure(rows, registry[stage], grades, words, stage) for stage in STAGES}
    accepted = {rows[i]["id"] for i in registry["strict"] if accept(grades[i])}
    by_document = {}
    for doc in pilot["docs"]:
        selected = [r for r in rows if r["doc"] == doc["id"] and member(r, "strict")]
        good = [r for r in selected if r["id"] in accepted]
        result = dict(words=doc["words"], n=doc["n"], raw=shape(selected), reviewed=shape(good))
        result["reviewed"]["positions_per_100"] = round(100*result["reviewed"]["positions"]/doc["words"], 4)
        by_document[doc["id"]] = result
    return dict(words=words, n=sum(d["n"] for d in pilot["docs"]), reviewed=len(grades),
                stages=main, documents=by_document)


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
            records.append(dict(id=r["id"], text_sha256=hashlib.sha256(r["edited"].encode()).hexdigest(),
                                meaning=bool(int(code)&4), grammar=bool(int(code)&2), natural=bool(int(code)&1)))
    grades = {}
    for i, r in zip(order, records, strict=True):
        if r["id"] != rows[i]["id"] or hashlib.sha256(rows[i]["edited"].encode()).hexdigest() != r["text_sha256"]:
            raise ValueError("Unexpected proposal or review order")
        grades[i] = r
    return grades


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "pairs", "blind"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--cap", type=int, default=80)
    cli.add_argument("--grades", type=Path)
    cli.add_argument("--save-labels", type=Path)
    cli.add_argument("--output", type=Path)
    opt = cli.parse_args()
    pilot = json.loads(opt.pilot.read_bytes())
    raw = opt.pairs.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pilot["pairs_sha256"]:
        raise ValueError("Unexpected proposal file")
    rows = json.loads(raw)
    order, registry = sampling(rows, opt.cap)
    dump(opt.blind, [dict(number=j+1, original=rows[i]["original"], edited=rows[i]["edited"])
                     for j,i in enumerate(order)])
    print("sample", len(order), {k: len(v) for k,v in registry.items()})
    if opt.grades:
        grades = decode(rows, order, opt.grades)
        if opt.save_labels:
            dump(opt.save_labels, list(grades.values()))
        result = report(rows, pilot, registry, grades)
        if opt.output:
            dump(opt.output, result)
        print(result["stages"])
