"""Frozen two-edit diagnostic. The same changed text is supplied to all absolute readers."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import gammaincc

from research.edit_alignment.edits import changes
from research.edit_lpp.reader import Hit, diagnostic, evaluate
from research.pivot_choice.features import tokenizer
from wassermark.exp_scan import contributions
from wassermark.local_race import LocalRace
from wassermark.projected_race import ProjectedRace
from wassermark.wordcode import MIN_WORDS, words

LEVEL = (.01, .001)
TYPES = ("sub", "del", "ins")
FRACTIONS = (10, 30, 50, 70, 90)
GROUPS = {"absolute": [f"ar-{i:02}" for i in range(12)] + [f"ar4-{i:02}" for i in range(4)],
          "local": [f"ar4local-{i:02}" for i in range(8)]}


def changed(text, race):
    raw = words(text)
    n = len(race.ids(text))
    yield "clean", (), text, ()
    single = {label: (pos, value) for label, pos, value in changes(text)}
    for kind in TYPES:
        for combination in combinations(FRACTIONS, 2):
            edited = raw.copy()
            offsets = []
            for location in reversed(combination):
                i, value = single[kind+"_"+str(location)]
                replacement = [] if kind == "del" else [words(value)[i]]
                edited[i:i+int(kind != "ins")] = replacement
                offsets.append(n-len(race.ids(value)))
            visible = " ".join(edited)
            if n-len(race.ids(visible)) != sum(offsets):
                raise ArithmeticError("nonadditive isolated edit lengths")
            yield kind, combination, visible, tuple(reversed(offsets))


def read_local(race, text, presence):
    ids = race.ids(text)
    if not ids or len(words(text)) < MIN_WORDS:
        return Hit(1., None, 0)
    u = [race.uniform(pos, t) for pos, t in zip(race.addresses(ids), ids, strict=True)]
    y = contributions(u)
    sums = y[1:].sum(axis=-1) if presence else y.sum(axis=-1)
    p = min(1., len(sums)*float(gammaincc(len(ids), sums.max())))
    return Hit(p, None if presence else int(sums.argmax()), 0)


def load(path, method):
    rows = [r for line in path.read_text().splitlines() if
            (r := json.loads(line))["scheme"] == method and r["edit"] == "clean"
            and r["group"] in GROUPS[method]]
    if sorted(r["group"] for r in rows) != sorted(GROUPS[method]):
        raise ValueError("unexpected set of responses")
    return rows


def trial(rows, tok):
    results = []
    timing = defaultdict(list)
    for r in rows:
        mode = r["scheme"]
        bit = r["bit"]
        key = np.random.default_rng([8, r["key"]]).bytes(32)
        race = (ProjectedRace if mode == "absolute" else LocalRace)(tok, key)
        for kind, where, candidate, offsets in changed(r["text"], race):
            t = process_time()
            if mode == "absolute":
                hits, fields = evaluate(race, candidate, presence=bit is None)
            else:
                hits = {"LocalRace": read_local(race, candidate, bit is None)}
            timing[mode].append((process_time()-t)*1000)
            if mode == "absolute" and kind != "clean":
                hits["known_size"] = diagnostic(fields, offsets)
            # -1 is no signal, -2 the presence-only marker.
            target = -2 if bit is None else bit
            accepted = {
                name: [(-2 if h.code is None else int(h.code)) if h.p <= a else -1 for a in LEVEL]
                for name, h in hits.items()
            }
            group = r["group"]
            results.append(dict(group=group, question=int(group[-2:]), operation=kind,
                                edits=where, offsets=offsets, expected=target,
                                depth=hits["B1b"].depth if mode == "absolute" else 0,
                                decisions=accepted))
    return results, {k: np.percentile(v, [50, 95]).tolist() for k, v in timing.items()}


def summarize(rows, alpha):
    j = LEVEL.index(alpha)
    out = {}
    for method in rows[0]["decisions"]:
        if method == "known_size" and any(r["operation"] == "clean" for r in rows):
            continue
        by_question = defaultdict(list)
        counts = dict(correct=0, wrong=0, miss=0, two_accepted=0)
        for r in rows:
            h = r["decisions"][method][j]
            correct = int(h == r["expected"])
            by_question[r["question"]].append(correct)
            counts["correct" if correct else "miss" if h == -1 else "wrong"] += 1
            if method == "B1b" and h != -1 and r["depth"] == 2:
                counts["two_accepted"] += 1
        question_rates = {str(q): float(np.mean(v)) for q, v in sorted(by_question.items())}
        out[method] = dict(n=len(rows), **counts, by_question=question_rates,
                           mean=float(np.mean(list(question_rates.values()))))
    return out


def summarize_all(results, alpha):
    samples = defaultdict(list)
    for r in results:
        kind = r["operation"]
        cohort = r["group"].split("-")[0]
        schemes = ["all", cohort] if cohort != "ar4local" else [
            "local_all", "local_bit" if r["expected"] != -2 else "local_presence"]
        for scheme in schemes:
            samples[scheme+"/"+kind].append(r)
            if kind != "clean":
                samples[scheme+"/edited"].append(r)
                label = "both" if all(r["offsets"]) else "one_or_none"
                samples[scheme+"/"+label].append(r)
    return {key: summarize(rows, alpha) for key, rows in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("absolute", "local", "tokenizer", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = load(args.absolute, "absolute")+load(args.local, "local")
    signatures = {r["group"]: hashlib.sha256(r["text"].encode()).hexdigest() for r in rows}
    answers, elapsed = trial(rows, tokenizer(args.tokenizer))
    table = {str(a): summarize_all(answers, a) for a in LEVEL}
    primary = table[str(LEVEL[0])]
    edited, clean = primary["all/edited"], primary["all/clean"]
    gate = dict(gain_vs_B1=edited["B1b"]["mean"]-edited["B1"]["mean"] >= .05,
                gain_vs_penalty=edited["B1b"]["mean"]-edited["penalty"]["mean"] >= .03,
                retained_clean=clean["B1b"]["correct"] >= clean["B1"]["correct"]-1,
                latency=elapsed["absolute"][0] < 100.)
    out = dict(levels=LEVEL, signatures=signatures, time_ms=elapsed, gate=gate, summary=table,
               decision_legend={"-1": "miss", "-2": "presence"}, results=answers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save = args.out.with_suffix(".jsonl")
    save.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in out.pop("results")))
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False)+"\n")
    for k in ("all/edited", "all/clean", "all/both", "ar4/edited", "local_bit/edited"):
        print(k, {name: (x["correct"], round(x["mean"], 4)) for name, x in primary[k].items()})
    print(gate, elapsed)


if __name__ == "__main__":
    main()
