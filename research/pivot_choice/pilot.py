"""Run B3 and scalar controls on the frozen P8a/L3 edit panel."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np

from research.diffusion.align import digest
from research.pivot_choice.features import Model, tokenizer
from research.pivot_choice.scores import (
    METHODS, READERS, Pivotal, controls, decide, li_reference, scores,
)
from wassermark.projected_race import ProjectedRace
from wassermark.wordcode import MIN_WORDS, words

A = (.01, .001)
PILOT = [f"ar-{i:02}" for i in range(12)] + [f"ar4-{i:02}" for i in range(4)]


def read(tok, model, text, key, ref, message=True):
    # The bit value and the edit location are unavailable here.
    t = process_time()
    race = ProjectedRace(tok, np.random.default_rng([8, key]).bytes(32))
    ids = race.ids(text)
    n = len(ids)
    if n == 0 or len(words(text)) < MIN_WORDS:
        return {k: np.ones(2 if message else 1) for k in METHODS}, ids, None
    x = np.array([race.uniform(j, v) for j, v in enumerate(ids)])
    u = np.stack((1-x, x)) if message else x[None]
    r, p = model.features(tok, text, ids)
    out = {}
    elapsed = None
    for name in READERS:
        distribution = Pivotal.from_table(scores(r, p, name))
        out[name] = distribution.pvalues(u)
        if name == "full":
            elapsed = (process_time()-t)*1000
    out.update(controls(u, ref))
    return out, ids, elapsed


def evaluate(rows, tok, model):
    lengths = [len(ProjectedRace(tok, bytes(32)).ids(r["text"])) for r in rows]
    ref = li_reference(lengths)
    results, elapsed, meta = [], [], []
    for row in rows:
        bit = row["bit"]
        readings, ids, ms = read(tok, model, row["text"], row["key"], ref, bit is not None)
        if ms is not None:
            elapsed.append(ms)
        decisions = [[decide(readings[name], alpha) for name in METHODS] for alpha in A]
        meta.append(dict(group=row["group"], edit=row["edit"], bit=1 if bit is None else bit,
                         length=len(ids), words=len(words(row["text"])), id=row["id"],
                         canonical=hashlib.sha256(np.array(ids, dtype="<i4").tobytes()).hexdigest()))
        results.append(decisions)
    z = np.asarray(results)
    clean = {r["group"]: i for i, r in enumerate(meta) if r["edit"] == "clean"}
    for i, r in enumerate(meta):
        j = clean[r["group"]]
        r["change"] = r["length"]-meta[j]["length"]
        if r["edit"] == "typed" and (r["canonical"] != meta[j]["canonical"] or not np.array_equal(z[i], z[j])):
            raise ArithmeticError("retyping changed the visible sequence or decision")
    return z, meta, elapsed


def breakdown(z, meta):
    members = defaultdict(list)
    for i, r in enumerate(meta):
        operation = r["edit"].split("_")[0]
        members[operation].append(i)
        cohort = r["group"].split("-")[0]
        members[f"{cohort}/{operation}"].append(i)
        if operation in ("sub", "ins", "del"):
            suffix = "shift" if r["change"] else "no_shift"
            members[operation+"/"+suffix].append(i)
            members[r["edit"]].append(i)
    labels = np.array([r["bit"] for r in meta])
    out = {}
    for family, ids in members.items():
        subset = z[ids]
        truth = subset == labels[ids, None, None]
        wrong = (subset >= 0) & ~truth
        summary = dict(n=len(ids), groups=len({meta[j]["group"] for j in ids}),
                       median_bpe=float(np.median([meta[j]["length"] for j in ids])))
        for j, alpha in enumerate(A):
            summary[str(alpha)] = {name: [int(truth[:, j, k].sum()), int(wrong[:, j, k].sum()),
                                          int((subset[:, j, k] == -2).sum())]
                                   for k, name in enumerate(METHODS)}
        out[family] = summary
    return out


def gate(data):
    sub, clean = data["sub"]["0.01"], data["clean"]["0.01"]
    if data["sub"]["n"] != 5*data["clean"]["n"]:
        raise ArithmeticError("unbalanced substitution panel")
    return {
        "gain_vs_ars": (sub["full"][0]-sub["ars"][0])/data["sub"]["n"] >= .05,
        "gain_vs_flat": (sub["full"][0]-sub["flat"][0])/data["sub"]["n"] >= .01,
        "clean": clean["full"][0] >= clean["ars"][0]-1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "tokenizer", "model", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = [r for line in args.data.read_text().splitlines() if
            (r := json.loads(line))["group"] in PILOT and r["scheme"] == "absolute"]
    if len(rows) != 17*len(PILOT) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("unexpected number of edits")
    model = Model.load(args.model)
    z, meta, elapsed = evaluate(rows, tokenizer(args.tokenizer), model)
    summary = breakdown(z, meta)
    groups = []
    for name in PILOT:
        rows_in_group = [j for j, r in enumerate(meta) if r["group"] == name]
        groups.append(dict(name=name, ids=[meta[j]["id"] for j in rows_in_group],
                           decisions=z[rows_in_group].tolist()))
    sha = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    result = dict(sha256=sha, tokenizer_sha256=digest(args.tokenizer), groups=len(groups),
                  available=model.available.tolist(), positions=model.positions.tolist(),
                  methods=METHODS, alpha=A, summary_order=["correct", "wrong", "ambiguous"],
                  order="group/id/alpha/method", miss=-1, tie=-2, by_group=groups, summary=summary,
                  time_ms=np.percentile(elapsed, [50, 95]).tolist(), gate=gate(summary))
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=1)+"\n")
    for mode in ("sub", "clean", "sub/shift", "sub/no_shift"):
        print(mode, summary.get(mode, {}).get("0.01", {}), flush=True)
    print("gate", result["gate"], "ms", result["time_ms"], flush=True)


if __name__ == "__main__":
    main()
