"""Sensitivity to removing the inherited scope veto in the development split."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from .census import dump
from .review import decode
from research.meaning_constructions.review import shape
from wassermark.meaning_phrases import _protected


def modes(record, edge):
    audit = record["audit"]
    multi = record["multi"]
    sim = edge["sim"]
    if (not audit["safe"] or not edge["sources"] or edge["mean"] < .68
            or max(edge["ranks"]) > 5 or sim["reciprocal"] < .08
            or min(sim["left"][0], sim["right"][0]) < .55
            or min(audit[c] for c in ("native_l", "native_r", "native_punct")) < 1):
        return ()
    if multi:
        if audit["role"] not in ("advmod", "obl", "case", "discourse", "parataxis", "cc", "mark"):
            return ()
    elif (audit["pos"] not in ("ADV", "PART") or audit["pos"] != audit["new_pos"]
          or not audit["exact"] or audit["role"] == "fixed"):
        return ()
    u, v = edge["u"], edge["v"]
    accept = not _protected(u, v)
    result = ["role"]
    if accept:
        result.append("protected")
    if accept or " " in u and " " in v:
        result.append("either_multi")
    if (sim["purity"] >= .2 and sim["balance"] >= .1 and edge["mean"] >= .72
            and min(audit["native_slot"], audit["edge_punct"]) >= 1):
        result.append("balance")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "pairs", "blind"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--grades", type=Path)
    cli.add_argument("--save-labels", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    profile = json.loads(args.profile.read_bytes())
    edges = {(r["u"], r["v"]):r for r in profile["edges"]}
    rows = json.loads(args.pairs.read_bytes())
    groups = {i: modes(r, edges[tuple(sorted((r["u"],r["v"])))]) for i,r in enumerate(rows)}
    all_ids = [i for i in groups if groups[i]]
    prior = {} if not args.prior else {g["id"]:g for g in json.loads(args.prior.read_bytes())}
    known = {i: prior[rows[i]["id"]] for i in all_ids if rows[i]["id"] in prior}
    for i, g in known.items():
        assert hashlib.sha256(rows[i]["edited"].encode()).hexdigest() == g["text_sha256"]
    order = [i for i in all_ids if i not in known]
    random.Random(10304).shuffle(order)
    order = order[:150]
    dump(args.blind, [dict(number=j+1, original=rows[i]["original"], edited=rows[i]["edited"])
                      for j,i in enumerate(order)])
    print("pool", len(all_ids), "additional", len(order), "known", len(known))
    if args.grades:
        grades = decode(rows, order, args.grades)
        if args.save_labels:
            dump(args.save_labels, list(grades.values()))
        grades.update(known)
        result = {}
        for key in ("role", "protected", "either_multi", "balance"):
            indexes = [i for i in groups if key in groups[i]]
            reviewed = [i for i in indexes if i in grades]
            passed = [i for i in reviewed if all(grades[i][s] for s in ("meaning", "grammar", "natural"))]
            summary = dict(raw=shape([rows[i] for i in indexes]), reviewed=len(reviewed),
                           accepted=len(passed), meaning=sum(grades[i]["meaning"] for i in reviewed))
            if len(reviewed) == len(indexes):
                summary["good"] = shape([rows[i] for i in passed])
            result[key] = summary
        print(result)
        if args.output:
            dump(args.output, result)
