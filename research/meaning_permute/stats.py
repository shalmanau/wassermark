"""Recompute S90 audit metrics, distinguishing review and formal coverage."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from .pilot import dump
from .review import draw, remainder


def auc(positive, negative):
    if not positive or not negative:
        return None
    wins = sum((x > y) + 0.5 * (x == y) for x in positive for y in negative)
    return round(wins / (len(positive) * len(negative)), 4)


def accuracy(grade):
    return grade["meaning"] and grade["grammar"] and grade["natural"]


def counts(subset):
    return {
        "n": len(subset),
        "meaning": sum(g["meaning"] for g in subset),
        "grammar": sum(g["grammar"] for g in subset),
        "natural": sum(g["natural"] for g in subset),
        "joint": sum(accuracy(g) for g in subset),
    }


def coverage(pairs, docs):
    cells = Counter((r["doc"], r["sentence"]) for r in pairs)
    bits = {
        doc: sum(math.log2(1 + count) for (key, _), count in cells.items() if key == doc)
        for doc in docs
    }
    return {
        "n": len(pairs),
        "sentences": len(cells),
        "at_least_18": sum(k >= 18 for k in bits.values()),
        "bits": {k: round(v, 3) for k, v in bits.items()},
    }


def delta(scores):
    return {i: b-a for i, (a, b) in scores.items()}


def report(rows, pilot, grades, grammar, conditional=None, causal=None, rank=None, extra=None):
    rows = [r for r in rows if r["doc"].startswith("ru-")]
    docs = [d["id"] for d in pilot["ru"]["docs"]]
    pairs = {r["id"]: r for r in rows}
    if extra is not None:
        grades = grades + extra
    keys = [g["id"] for g in grades]
    expected = draw(rows) + (remainder(rows) if extra is not None else [])
    if keys != [r["id"] for r in expected]:
        raise ValueError("Wrong review sample")
    for grade in grades:
        if hashlib.sha256(pairs[grade["id"]]["to"].encode()).hexdigest() != grade["text_sha256"]:
            raise ValueError(f"Wrong edit for {grade['id']}")
    if set(grammar) != set(pairs):
        raise ValueError("Grammar model did not score every edit")
    scores = {
        "negative_cost": {k: -p["cost"] for k, p in pairs.items()},
        "rucola": {k: p[1] for k, p in grammar.items()},
        "rucola_delta": delta(grammar),
    }
    gates = {"rucola": [0.90], "rucola_delta": [0]}
    for name, numbers, thresholds in (("t5_delta", conditional, [-2.5, 0]), ("qwen_delta", causal, [0])):
        if numbers:
            scores[name] = delta(numbers)
            gates[name] = thresholds
    if rank:
        if set(rank) != set(pairs):
            raise ValueError("Expected an S93 score for every edit")
        scores["s93"] = rank
        gates["s93"] = [-1]
        if conditional:
            scores["s93_t5"] = {k: rank[k] + 0.25*v for k, v in scores["t5_delta"].items()}
            gates["s93_t5"] = [-1]
    result = {
        "sample": counts(grades),
        "first": counts([g for g in grades if pairs[g["id"]]["rank"] == 0]),
        "other": counts([g for g in grades if pairs[g["id"]]["rank"] != 0]),
        "all": coverage(rows, docs),
        "auroc": {},
        "gates": {},
    }
    result["by_doc"] = {
        doc: counts([g for g in grades if pairs[g["id"]]["doc"] == doc]) for doc in docs
    }
    result["joint_auc_leave_one_doc_out"] = {}
    if extra is not None:
        valid = [pairs[g["id"]] for g in grades if accuracy(g)]
        result["reviewed"] = coverage(valid, docs)
    for name, values in scores.items():
        by_metric = {}
        for label in ("meaning", "grammar", "natural", "joint"):
            positive, negative = [], []
            for g in grades:
                accepted = accuracy(g) if label == "joint" else g[label]
                (positive if accepted else negative).append(values[g["id"]])
            by_metric[label] = auc(positive, negative)
        result["auroc"][name] = by_metric
        by_doc = {}
        for omitted in docs:
            positive, negative = [], []
            for g in grades:
                if pairs[g["id"]]["doc"] != omitted:
                    (positive if accuracy(g) else negative).append(values[g["id"]])
            by_doc[omitted] = auc(positive, negative)
        result["joint_auc_leave_one_doc_out"][name] = by_doc
        for threshold in gates.get(name, []):
            good = {key for key, v in values.items() if v >= threshold}
            g = counts([g for g in grades if g["id"] in good])
            g["precision"] = round(g["joint"]/g["n"], 4) if g["n"] else None
            g["recall"] = round(g["joint"]/result["sample"]["joint"], 4) if result["sample"]["joint"] else None
            if set(values) == set(pairs):
                g["formal"] = coverage([r for r in rows if r["id"] in good], docs)
                if extra is not None:
                    g["reviewed"] = coverage([r for r in valid if r["id"] in good], docs)
            result["gates"][f"{name}>={threshold}"] = g
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "pilot", "grades", "grammar", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--t5", type=Path)
    cli.add_argument("--qwen", type=Path)
    cli.add_argument("--rank", type=Path)
    cli.add_argument("--remainder", type=Path)
    args = cli.parse_args()
    if hashlib.sha256(args.pairs.read_bytes()).hexdigest() != json.loads(args.pilot.read_bytes())["pairs_sha256"]:
        raise ValueError("Unexpected full lattice")
    result = report(*(json.loads(p.read_bytes()) if p else None
                      for p in (args.pairs, args.pilot, args.grades, args.grammar, args.t5, args.qwen, args.rank, args.remainder)))
    dump(args.output, result)
    print(result["sample"], result["auroc"])
