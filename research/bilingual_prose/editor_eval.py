"""Prespecified strict and one-gap diagnostic readers for S20c."""
from __future__ import annotations

import argparse
from itertools import product
import json
from math import sqrt
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtr

from .editor_data import EDITS, VIEWS, read_run
from .editor_tasks import ARMS, HERE, KEYS, TOPICS
from .prepare import sha
from .reader import Reader, TOKEN, coordinates, normalize, split

ALPHA = (.001, .01)


def paths(rows, seed):
    """Row features must be unit vectors; return (label, score) in a fixed order."""
    n = len(rows)
    if n == 0:
        return []

    def term(row, j):
        return sum(weight * coordinates(j, token, [seed])[0] for token, weight in row.items())

    diag = np.array([term(row, j) for j, row in enumerate(rows)])
    base = np.r_[0., diag.cumsum()]
    out = [("strict", base[-1] / sqrt(n))]
    if n > 1:
        back = np.array([term(row, j) for j, row in enumerate(rows[1:])])
        delta = np.r_[back[::-1].cumsum()[::-1], 0.]
        out += [(f"drop-{i}", (base[i] + delta[i]) / sqrt(n - 1)) for i in range(n)]
    ahead = np.array([term(row, j+1) for j, row in enumerate(rows)])
    delta = np.r_[ahead[::-1].cumsum()[::-1], 0.]
    out += [(f"skip-{i}", (base[i] + delta[i]) / sqrt(n)) for i in range(n + 1)]
    return out


def evaluate_view(reader, text, seed, original):
    start = time.process_time()
    strict = reader.pvalue(text, seed)
    mid = time.process_time()
    rows = [reader.vector(sentence) for sentence in split(text)]
    candidates = paths(rows, seed)
    elapsed = time.process_time() - mid
    if candidates:
        assert abs(float(ndtr(-candidates[0][1])) - strict) <= 1e-12
        name, best = max(candidates, key=lambda x:x[1])
        diagnostic = min(1., len(candidates) * float(ndtr(-best)))
    else:
        name, diagnostic = "empty", 1.
    first, last = [TOKEN.findall(normalize(s)) for s in (original, text)]
    def trigrams(words):
        return set(zip(words, words[1:], words[2:]))
    source = trigrams(first)
    common = len(source & trigrams(last)) / max(1, len(source))
    return dict(n=len(rows), words=len(last), retained_trigrams=common, identical=first == last,
                strict=strict, diagnostic=diagnostic, path=name, multiplicity=len(candidates)), (
                    mid - start, elapsed)


def details(data, reader):
    results, cpu = [], []
    for (topic, arm, creator), group in data.items():
        for seed in KEYS if creator is None else [creator]:
            row = dict(topic=topic, arm=arm, seed=seed)
            for view in VIEWS:
                stats, timing = evaluate_view(reader, group[view], seed, group["original"])
                if view != "original":
                    stats.update(id=group[view + "_id"], capped=group[view + "_capped"])
                row[view] = stats
                cpu.append(timing)
            results.append(row)
    assert len(results) == len(TOPICS) * len(ARMS) * len(KEYS)
    return results, np.median(cpu, axis=0).tolist()


def pair_counts(block, field, edit, alpha):
    a = [r["original"][field] <= alpha for r in block]
    b = [r[edit][field] <= alpha for r in block]
    both = sum(x and y for x, y in zip(a, b, strict=True))
    return dict(n=len(block), original=sum(a), edited=sum(b), joint=both,
                retention=both/sum(a) if any(a) else None)


def counts(rows):
    reports = []
    for field, topic, edit, arm in product(("strict", "diagnostic"), (*TOPICS, "all"), EDITS, ARMS):
        block = [r for r in rows if r["arm"] == arm and (topic == "all" or r["topic"] == topic)]
        record = dict(reader=field, topic=topic, edit=edit, arm=arm)
        record["levels"] = {alpha: pair_counts(block,field,edit,alpha) for alpha in ALPHA}
        reports.append(record)
    return reports


def block_pvalue(delta):
    """One-sided paired randomization diagnostic with topics sharing a seed."""
    total = sum(delta)
    distribution = [0]
    for v in delta:
        distribution = [p + s*v for p in distribution for s in (-1, 1)]
    return sum(z >= total for z in distribution) / len(distribution)


def holm(pvalues):
    out = {}
    prev = 0.
    for j, key in enumerate(sorted(pvalues, key=pvalues.get)):
        prev = min(1., max(prev, (len(pvalues) - j) * pvalues[key]))
        out[key] = prev
    return out


def paired(rows):
    tests, gates = {}, {}
    for edit in EDITS:
        def success(r):
            return r["original"]["strict"] <= .001 and r[edit]["strict"] <= .001

        by_cell = {(r["topic"],r["seed"],r["arm"]): int(success(r)) for r in rows}
        assert len(by_cell) == len(TOPICS)*len(KEYS)*len(ARMS)
        for arm in ("A", "half"):
            delta = [sum(by_cell[t,k,"dual"] - by_cell[t,k,arm] for t in TOPICS) for k in KEYS]
            tests[f"{edit}/{arm}"] = dict(delta=delta, p=block_pvalue(delta))
        enough = [sum(by_cell[t,k,"dual"] for k in KEYS) for t in TOPICS]
        controls = [r for r in rows if r["arm"] == "plain"]
        gates[edit] = dict(
            at_least_three=sum(enough) >= 3, both_topics=min(enough) > 0,
            above_A=sum(tests[f"{edit}/A"]["delta"]) > 0,
            no_plain=all(r[v]["strict"] > .001 for r in controls for v in ("original",edit))
        )
    for k, p in holm({k:v["p"] for k, v in tests.items()}).items():
        tests[k]["holm"] = p
    return tests, gates


def structure(data, rows):
    # One row per task, not 12 replicas of each unselected control.
    out = {}
    for topic, edit in product(TOPICS, EDITS):
        group = [r for r in rows if r["topic"] == topic and
                 (r["arm"] != "plain" or r["seed"] == KEYS[0])]
        assert len(group) == 37
        change = [r[edit]["n"] - r["original"]["n"] for r in group]
        out[f"{topic}/{edit}"] = dict(
            n=len(group), capped=sum(r[edit]["capped"] for r in group),
            empty=sum(r[edit]["n"] == 0 for r in group), unchanged_n=change.count(0),
            original_n=sorted(set(r["original"]["n"] for r in group)),
            delta_histogram={str(i):change.count(i) for i in sorted(set(change))},
            identical=sum(r[edit]["identical"] for r in group),
            median_words=float(np.median([r[edit]["words"] for r in group])),
            median_trigrams=float(np.median([r[edit]["retained_trigrams"] for r in group])))
    return dict(by_edit=out, distinct_sources=len({x["original"] for x in data.values()}))


def run(root, cache):
    record, data = read_run(root)
    reader = Reader(cache,"hard")
    rows, timings = details(data,reader)
    tests, gates = paired(rows)
    return dict(run=record, outputs_sha256=sha(root / "outputs.jsonl"),
                structure=structure(data,rows), paired=tests, gate=gates, counts=counts(rows),
                median_cpu_ms=dict(strict=1000*timings[0], diagnostic=1000*timings[1]), rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("cache",type=Path)
    args = ap.parse_args()
    result = run(args.run,args.cache)
    (HERE / "editor_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for group in result["counts"]:
        if group["topic"] == "all":
            print(group["reader"],group["edit"],group["arm"],group["levels"][.001])
    print("gate",result["gate"])
