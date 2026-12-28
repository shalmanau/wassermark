"""Run pre-GPU mechanism checks and the independent GSM8K null stress test."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from scipy.stats import binomtest

from .reader import Matcher, METHODS
from .render import paragraph
from .worlds import DOMAINS, PUBLIC, book, book_mask

GSM_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
SEEDS = (*PUBLIC, *range(631400, 631421))
CUTS = {"1%": Fraction(1, 100), "0.1%": Fraction(1, 1000)}


def tally(count: Counter, match, key: int) -> None:
    count["n"] += 1
    count["eligible"] += int(bool(match.pairs))
    count["complete"] += int(bool(match.triples))
    p = match.pvalue(key)
    for name, threshold in CUTS.items():
        count[name] += int(p <= threshold)


def report(count: Counter, intervals: bool = False) -> dict:
    data = dict(count)
    if intervals:
        for name in CUTS:
            ci = binomtest(count[name], count["n"]).proportion_ci(confidence_level=0.95)
            data["ci_" + name] = (ci.low, ci.high)
    return data


def positive(matcher: Matcher) -> dict:
    out = {}
    conditions = [(v, None) for v in ("digits", "words", "units", "russian")]
    conditions.extend(("digits", i) for i in range(3))
    for variant, drop in conditions:
        name = variant if drop is None else "drop" + str(drop)
        counts = {m: Counter() for m in METHODS}
        summary = {d.name: Counter() for d in DOMAINS}
        for seed in SEEDS:
            plans = book(seed)
            mask = book_mask(plans)
            for d, group in enumerate(plans):
                for index in group:
                    y = paragraph(d, index, variant, drop)
                    matches = matcher.match(y)
                    for m, f in matches.items():
                        tally(counts[m], f, mask)
                    tally(summary[DOMAINS[d].name], matches["Any2"], mask)
        out[name] = {m: report(v) for m, v in counts.items()}
        out[name]["by_domain"] = {m: report(v) for m, v in summary.items()}
        print(name, [(m, counts[m]["1%"], counts[m]["0.1%"]) for m in METHODS])
    return out


def negative(matcher: Matcher, path: Path) -> dict:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != GSM_SHA:
        raise ValueError("GSM8K train hash changed")
    rows = [json.loads(v) for v in raw.splitlines()]
    masks = {str(seed): book_mask(book(seed)) for seed in PUBLIC}
    out = {}
    for pair in (False, True):
        group = "both" if pair else "answer"
        counts = {m: {s: Counter() for s in masks} for m in METHODS}
        t0 = time.process_time()
        for row in rows:
            text = re.sub(r"<<[^<>]*>>", "", row["answer"].split("####")[0])
            if pair:
                text = row["question"] + "\n" + text
            for m, f in matcher.match(text).items():
                for seed, mask in masks.items():
                    tally(counts[m][seed], f, mask)
        duration = time.process_time() - t0
        out[group] = {m: {s: report(c, True) for s, c in seeds.items()} for m, seeds in counts.items()}
        out[group]["cpu_seconds"] = duration
        print(group, len(rows), duration, [(s, dict(c)) for s, c in counts["Any2"].items()])
    return out


def go(data: dict) -> bool:
    for name, variants in data["scripted"].items():
        v = variants["Any2"]
        if v["0.1%"] < v["n"] * (0.95 if name in ("words", "units", "russian") else 1):
            return False
    return all(c["ci_1%"][0] <= .01 for g in data["gsm8k"].values() for c in g["Any2"].values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gsm", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    t0 = time.process_time()
    matcher = Matcher()
    data = {"index_cpu_seconds": time.process_time() - t0, "gsm_sha256": GSM_SHA,
            "scripted": positive(matcher), "gsm8k": negative(matcher, args.gsm)}
    data["gpu_gate"] = go(data)
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print("gate", data["gpu_gate"])


if __name__ == "__main__":
    main()
