"""Aggregate by document. Never count perturbation copies as independent texts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean, median

from research.meaning_native.challenge import one

from .bench import model, read
from .certificate import compact

NAMES = ("I", "J", "raw")
SETS = ("test", "news")
MODES = ("delete", "replace", "insert")
POINTS = (1, 2, 3, 5, 10)


def load(path):
    return json.loads(path.read_text())


def payload(did):
    return int.from_bytes(Random(154000 + int(did)).randbytes(4), "big")


def recheck_edits(base, names):
    folder = Path(__file__).parents[1] / "meaning_release193" / "ratings"
    key = load(folder / "assignment.json")["edits"]
    proposals = load(folder / "change" / "review.json")
    result = {}
    for q in proposals:
        did = key[q["case"]]
        result[did] = {}
        for name in names:
            src = base / "covers" / f"{name}-32-1000-0-{did}.txt"
            mapping = result[did][name] = {}
            if not src.is_file():
                continue
            t = src.read_text()
            factory = model(name, base)
            assert read(t, 32, factory) == payload(did)
            for tag in ("word", "phrase"):
                try:
                    changed = one(t, q[tag], tag == "word")
                except ValueError:
                    mapping[tag] = "no_match"
                    continue
                got = read(changed, 32, factory)
                mapping[tag] = (
                    "exact" if got == payload(did) else "wrong" if got is not None else "absent"
                )
    out = {}
    for tag in ("word", "phrase"):
        out[tag] = {}
        for group in (names, names[:2]):
            common = [
                r
                for r in result.values()
                if all(r[x].get(tag) in {"exact", "absent", "wrong"} for x in group)
            ]
            out[tag]["matched_" + "-".join(group)] = {
                x: dict(Counter(r[x][tag] for r in common)) for x in group
            }
        for name in names:
            out[tag][name] = dict(Counter(r[name].get(tag, "unsent") for r in result.values()))
    return dict(totals=out, records=result)


def protection(base, all_cases, names):
    out = {}
    for cohort, subjects in all_cases.items():
        out[cohort] = {}
        for name in names:
            records = {}
            for did, case in subjects.items():
                if not case[name]["sent"]:
                    continue
                t = (base / "covers" / f"{name}-32-1000-0-{did}.txt").read_text()
                factory = model(name, base)
                assert read(t, 32, factory) == payload(did)
                proof = compact(t, max(POINTS), 44, factory)
                records[did] = [round(proof.fractions[j], 7) for j in POINTS]
            means = [round(mean(q), 5) for q in zip(*records.values())]
            medians = [round(median(q), 5) for q in zip(*records.values())]
            out[cohort][name] = dict(mean=means, median=medians, records=records)
            print("certificate", cohort, name, len(records), means, medians, flush=True)
    return dict(k=POINTS, sets=out)


def confidence(scores):
    """Paired, stratified 95% percentile bootstrap by original document."""
    rng = Random(194193)
    total = sum(map(len, scores))
    values = sorted(
        sum(sum(rng.choices(group, k=len(group))) for group in scores) / total for _ in range(5000)
    )
    point = sum(sum(g) for g in scores) / total
    return [round(x, 5) for x in (point, values[124], values[4874])]


def summarize(base):
    all_cases = {cohort: {} for cohort in SETS}
    totals = {}
    for cohort in SETS:
        totals[cohort] = {}
        for bits, length, seed, n in [
            (32, 1000, 0, 16),
            (32, 1000, 1, 3),
            (32, 1000, 2, 3),
            (8, 500, 0, 3),
            (16, 500, 0, 3),
        ]:
            label = f"{bits}-{length}-{seed}-{n}"
            totals[cohort][label] = {}
            for name in NAMES:
                report = load(base / f"{cohort}-{name}-{label}-0.json")
                totals[cohort][label][name] = report["totals"]
                if n == 16:
                    for case in report["records"]:
                        did = case.pop("id")
                        all_cases[cohort].setdefault(did, {})[name] = case
    paired = {}
    for label in ("sent", *MODES, "average"):

        def score(item):
            if label == "sent":
                return int(item["sent"])
            kinds = MODES if label == "average" else (label,)
            return mean(item.get("attacks", {}).get(m + ".right", 0) / 16 for m in kinds)

        pair = paired[label] = {}
        for baseline in ("J", "raw"):
            pair[baseline] = confidence(
                [
                    [score(r["I"]) - score(r[baseline]) for r in cases.values()]
                    for cases in all_cases.values()
                ]
            )
        print(label, pair, flush=True)
    natural = recheck_edits(base, NAMES)
    print("recorded edits", natural["totals"], flush=True)
    certificate = protection(base, all_cases, NAMES)
    return dict(
        order=MODES,
        totals=totals,
        delta_I_minus_baseline=paired,
        records=all_cases,
        natural=natural,
        certificate=certificate,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("base", type=Path)
    a.add_argument("dest", type=Path)
    args = a.parse_args()
    args.dest.write_text(json.dumps(summarize(args.base), ensure_ascii=False, indent=2) + "\n")
