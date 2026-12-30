"""One-feature AUCs on the same randomly sampled development and transfer controls."""
import argparse
import hashlib
import json
from pathlib import Path

from .census import dump
from .review import accept, decode, sampling


def signals(row, edge):
    sim = edge["sim"]
    audit = row["audit"]
    return dict(min_count=min(edge["a"],edge["b"]), reciprocal=sim["reciprocal"],
                purity=sim["purity"], mean=edge["mean"], sources=edge["sources"],
                morphology=min(sim["left"][0],sim["right"][0]),
                lexical=min(sim["lw"][1],sim["rw"][1]), position=sim["position"][0],
                punctuation=sim["layout"][0], slot=audit["edge_slot"],
                slot_native=audit["native_slot"], balance=sim["balance"])


def auc(y, x):
    positive = [v for k,v in zip(y,x,strict=True) if k]
    negative = [v for k,v in zip(y,x,strict=True) if not k]
    if not positive or not negative:
        return None
    wins = sum((p > n) + .5*(p == n) for p in positive for n in negative)
    return round(wins/(len(positive)*len(negative)), 4)


def compare(profile, pilot, pairs, labels, cap):
    raw = pairs.read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads(pilot.read_bytes())["pairs_sha256"]:
        raise ValueError("Unexpected proposals")
    rows = json.loads(raw)
    edges = {(e["u"],e["v"]): e for e in json.loads(profile.read_bytes())["edges"]}
    order, registry = sampling(rows, cap)
    grades = decode(rows, order, labels)
    results = {}
    for key in ("frequency", "similar"):
        indexes = registry[key]
        if not indexes:
            continue
        vectors = []
        for i in indexes:
            row = rows[i]
            vectors.append(signals(row, edges[tuple(sorted((row["u"],row["v"])))]))
        result = {"n": len(indexes)}
        for goal, criterion in (("joint",accept), ("meaning", lambda g:g["meaning"])):
            y = [criterion(grades[i]) for i in indexes]
            values = {k:auc(y,[v[k] for v in vectors]) for k in vectors[0]}
            result[goal] = dict(positive=sum(y), auc=values)
        results[key] = result
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "pilot", "pairs", "labels", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--cap", type=int, default=80)
    opt = cli.parse_args()
    dump(opt.output, compare(opt.profile, opt.pilot, opt.pairs, opt.labels, opt.cap))
