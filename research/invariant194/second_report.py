"""I195 primary technical checks. Resample whole articles in each corpus."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median

from .report import MODES, load
from .second import CASES, NAMES, SCENARIOS


def summarise(records, n):
    selected = [r for r in records if r["sent"]]
    attacks = Counter()
    for r in selected:
        attacks.update(r["attacks"])
    assert sum(attacks.values()) == len(selected) * n * len(MODES)
    positives = [attacks[t + ".right"] for t in MODES]
    wrong = sum(attacks[t + ".wrong"] for t in MODES)
    return dict(
        total=len(records),
        sent=len(selected),
        original=sum(r["original"] for r in records),
        right=positives,
        wrong=wrong,
        rate=round(sum(positives) / (len(records) * n * len(MODES)), 6),
        conditional=round(sum(positives) / (len(selected) * n * len(MODES)), 6)
        if selected
        else None,
        median_edits=median(r["k"] for r in selected) if selected else None,
        median_price=round(median(r["price"] for r in selected), 3) if selected else None,
    )


def read_case(base, cohort, bits, limit, seed, n):
    cases = {}
    for name in NAMES:
        path = base / f"{cohort}-{name}-{bits}-{limit}-{seed}-{n}-0.json"
        for record in load(path)["records"]:
            did = record["id"]
            cases.setdefault(did, {})[name] = record
    assert len(cases) == 40
    return cases


def boot(cases):
    rng = Random(195284)

    def article(records):
        sent = {}
        right = {}
        for name in NAMES:
            sent[name] = sum(r[name]["sent"] for r in records)
            right[name] = sum(
                r[name].get("attacks", {}).get(m + ".right", 0) for m in MODES for r in records
            )
        return (sent["C"], sent["I"], sent["J"], sent["raw"], right["C"], right["I"], right["J"])

    h = [[article(r) for r in docs.values()] for docs in cases.values()]
    keys = (
        "sent_C_minus_I",
        "sent_C_over_raw",
        "conditional_C_minus_I",
        "all_C_minus_I",
        "all_C_minus_J",
    )

    def aggregate(a, b):
        sc, si, sj, sr, rc, ri, rj = [sum(z) for z in zip(*(a + b))]
        return (
            (sc - si) / 240,
            sc / sr,
            (rc / sc - ri / si) / 24,
            (rc - ri) / 5760,
            (rc - rj) / 5760,
        )

    primary = aggregate(*h)
    draws = [aggregate(*(rng.choices(g, k=len(g)) for g in h)) for _ in range(5000)]
    result = {}
    for key, value, series in zip(keys, primary, zip(*draws)):
        order = sorted(series)
        result[key] = [round(num, 6) for num in (value, order[124], order[4874])]
    return result


def compact(records):
    return {
        name: [
            [
                int(r[name]["sent"]),
                *[r[name].get("attacks", {}).get(m + ".right", 0) for m in MODES],
                sum(r[name].get("attacks", {}).get(m + ".wrong", 0) for m in MODES),
            ]
            for r in records
        ]
        for name in NAMES
    }


def report(base):
    whole = {c: {} for c in CASES}
    table = {}
    for bits, limit, seed, n in SCENARIOS:
        label = f"{bits}-{limit}-{seed}-{n}"
        view = table[label] = {}
        total = []
        for c in CASES:
            rows = read_case(base, c, bits, limit, seed, n)
            view[c] = {model: summarise([r[model] for r in rows.values()], n) for model in NAMES}
            total.extend(rows.values())
            if bits == 32:
                for did, m in rows.items():
                    whole[c].setdefault(did, []).append(m)
        view["both"] = {name: summarise([r[name] for r in total], n) for name in NAMES}
    rows = [r for docs in whole.values() for trials in docs.values() for r in trials]
    primary = {name: summarise([r[name] for r in rows], 8) for name in NAMES}
    routed = summarise([r["I"] if r["I"]["sent"] else r["C"] for r in rows], 8)
    routed.pop("original")
    print("C, I, J, raw, ideal I or C sender")
    for result in (*primary.values(), routed):
        print(result)
    intervals = boot(whole)
    print("95% paired intervals", intervals)
    return dict(
        primary=primary,
        oracle_I_then_C=routed,
        intervals=intervals,
        fields=["sent", *MODES, "wrong"],
        order=MODES,
        attempts_per_type=8,
        seeds=[0, 1, 2],
        scenarios=table,
        records={c: {did: compact(r) for did, r in docs.items()} for c, docs in whole.items()},
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("base", type=Path)
    a.add_argument("output", type=Path)
    args = a.parse_args()
    args.output.write_text(json.dumps(report(args.base), ensure_ascii=False) + "\n")
