"""B2. External tests and complete one-edit audit. Save no user text or keys."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import prod
from pathlib import Path
import time

import numpy as np

from research.lexical.coverage import hc3
from research.prose_context.prepare import fetch_xml, read_news
from wassermark import robust_words as b
from wassermark import wordcode as p
from wassermark.evaluation import rate


SEEDS = (2027, 2039, 2053)
PROBES = tuple(group.split()[0] for group in b.VOCABULARY)
METHODS = ("B2", "uncalibrated", "P5")
HERE = Path(__file__).parent


def instance(method, seed):
    rng = np.random.default_rng([48210, seed])
    key = rng.bytes(32)
    if method == "P5":
        return p.WordCode(key, int(rng.integers(p.MODULUS)))
    return b.RobustWords(key, int(rng.integers(b.SIZE)), calibrated=method == "B2")


def exact_count(code, text, slots):
    """Count reachable *centres* over the independent random offset."""
    if isinstance(code, p.WordCode):
        mask = np.zeros(p.MODULUS, dtype=bool)
        mask[0] = True
        for slot in slots:
            src = code.weight(text[slot.start:slot.end])
            mask = np.logical_or.reduce([np.roll(mask, code.weight(o.text)-src) for o in slot.options])
        presence = np.logical_or.reduce([np.roll(mask, j) for j in range(p.MARKS)])
        return int(mask.sum()), float(mask.mean()), float(presence.mean())
    groups, need = code._groups(text, slots)
    if len(p.words(text)) <= p.MIN_WORDS:
        return 0, 0., 0.
    if prod(map(len, groups)) <= 4096:
        seen = {(b.ZERO, 0)}
        for g in groups:
            seen = {(b._plus(x, e.delta), min(need, n+e.extra)) for x, n in seen for e in g}
        count = sum(n == need for _, n in seen)
    else:
        mask = np.zeros((need+1, *b.RADICES), dtype=bool)
        mask[(0, *b.ZERO)] = True
        for g in groups:
            nxt = np.zeros_like(mask)
            for e in g:
                axis = tuple(i for i, d in enumerate(e.delta) if d)
                shift = tuple(e.delta[i] for i in axis)
                for n in range(need+1):
                    nxt[min(need, n+e.extra)] |= np.roll(mask[n], shift, axis) if axis else mask[n]
            mask = nxt
        count = int(mask[need].sum())
    return count, count/b.SIZE, count/b.SIZE


def price(original, slots, output):
    """Independent parse of an emitted wording into the approved lattice."""
    paths, prev = {0: 0.}, 0
    for s in slots:
        prefix = original[prev:s.start]
        new = {}
        for j, current in paths.items():
            for opt in s.options:
                fragment = prefix + opt.text
                if output.startswith(fragment, j):
                    nxt = j + len(fragment)
                    new[nxt] = min(new.get(nxt, np.inf), current+opt.cost)
        prev = s.end
        paths = new
    return min(cost for j, cost in paths.items() if output[j:] == original[prev:])


def perturb(tokens, rng, complete):
    for i, src in enumerate(tokens):
        yield "delete", tokens[:i] + tokens[i+1:]
        for v in PROBES:
            if v != src:
                yield "replace", tokens[:i]+[v]+tokens[i+1:]
    if complete:
        for i in range(len(tokens)+1):
            for v in PROBES:
                yield "insert", tokens[:i]+[v]+tokens[i:]
        for _ in range(64):
            changed = tokens.copy()
            for i in rng.choice(len(tokens), 2, replace=False):
                choices = [w for w in PROBES if w != tokens[i]]
                changed[i] = choices[int(rng.integers(len(choices)))]
            yield "two", changed


def audit(code, marked, message, seed, complete):
    out = {}
    typed = "    ".join(p.words(marked)).upper()
    if code.detect(typed) != code.detect(marked):
        raise ArithmeticError("the reader consumed formatting data")
    rng = np.random.default_rng([48211, seed, 16 if message is None else message])
    for mode, value in perturb(p.words(marked), rng, complete):
        info = code.detect(" ".join(value))
        correct = info["detected"] and info["number"] == message
        wrong = info["detected"] and not correct
        if isinstance(code, b.RobustWords) and (wrong or (mode != "two" and not correct)):
            raise ArithmeticError("the received word edit violated the coding theorem")
        r = out.setdefault(mode, Counter(n=0, correct=0, wrong=0))
        r["n"] += 1
        r["correct"] += int(correct)
        r["wrong"] += int(wrong)
        if "p" in info:
            r["correct_at_001"] += int(correct and info["p"] <= .001)
    return out


def quantiles(times):
    if not times:
        return {}
    return dict(n=len(times), median=float(np.median(times)), p95=float(np.quantile(times, .95)))


def trial(rows, method, seed, complete):
    code = instance(method, seed)
    timing = dict(mark_ms=[], read_ms=[], edited_price=[], edited_words=[])
    changes = {}
    counts = []
    negatives = 0
    for text, slots in rows:
        number, coverage, bare = exact_count(code, text, slots)
        negatives += int(code.detect(text)["detected"])
        issued = []
        for j in range(17):
            message = None if j == 16 else j
            start = time.process_time_ns()
            try:
                sent, claim = code.mark(text, slots, message)
            except p.MarkError:
                continue
            elapsed = (time.process_time_ns()-start)/1e6
            tic = time.process_time_ns()
            reply = code.detect(sent)
            timing["read_ms"].append((time.process_time_ns()-tic)/1e6)
            timing["mark_ms"].append(elapsed)
            if not claim["detected"] or claim["number"] != message or claim != reply:
                raise ArithmeticError("clean recovery failed")
            cost = price(text, slots, sent)
            timing["edited_price"].append(cost)
            timing["edited_words"].append(len(p.words(sent))-len(p.words(text)))
            issued.append(j)
            if complete or isinstance(code, b.RobustWords):
                for attack, stats in audit(code, sent, message, seed, complete).items():
                    changes.setdefault(attack, Counter()).update(stats)
        counts.append(dict(slots=len(slots), product=prod(len(s.options) for s in slots),
                           reachable=number, number=coverage, presence=bare, issued=issued))
    return dict(method=method, seed=seed, n=len(rows), sent=sum(len(r["issued"]) for r in counts),
                possible=17*len(rows), exact_coverage=float(np.mean([r["number"] for r in counts])),
                exact_presence=float(np.mean([r["presence"] for r in counts])),
                median_reachable=float(np.median([r["reachable"] for r in counts])),
                largest_reachable=max(r["reachable"] for r in counts),
                alarm=rate(negatives, len(rows)), edits=changes,
                costs={k: quantiles(v) for k, v in timing.items()},
                details=counts if len(rows) <= 8 else None)


def corpora(args):
    if not args.external:
        yield "example", [p.example()]
        return
    pairs, indexes = hc3(args.external)
    fixed = json.loads((HERE.parent / "lexical" / "revised.json").read_text())
    if indexes != fixed["indexes"]:
        raise ValueError("the P5a sample has changed")
    for mode, texts in pairs.items():
        yield mode, [(text, p.alternatives(text)) for text in texts]
    news = [" ".join(r["src"]) for r in read_news(fetch_xml(args.external))]
    yield "news", [(text, p.alternatives(text)) for text in news]
    if args.p6:
        files = sorted(args.p6.glob("*.json"))
        if len(files) != 14:
            raise ValueError("expected exactly 14 previously frozen P6a lattices")
        for family in ("live", "hc"):
            sample = []
            for file in files:
                if file.name.startswith("hc-") != (family == "hc"):
                    continue
                lattice = json.loads(file.read_text())["lattice"]
                text, slots = "", []
                for group in lattice:
                    if text:
                        text += " "
                    start = len(text)
                    text += group[0]["text"]
                    options = tuple(p.Option(item["text"], item["cost"]) for item in group)
                    slots.append(p.Choice(start, len(text), options))
                sample.append((text, slots))
            yield "p6_"+family, sample


def run(args):
    t = time.process_time()
    results = {}
    for family, documents in corpora(args):
        reports = results[family] = []
        for method in METHODS:
            for seed in SEEDS:
                row = trial(documents, method, seed, family == "example")
                print(family, method, seed, row["sent"], "/", row["possible"],
                      round(100*row["exact_coverage"], 6), "% offset coverage",
                      "alarms", row["alarm"]["k"], flush=True)
                reports.append(row)
    data = dict(groups=results, alpha=b.ALPHA, exact=b.EXACT, cpu_s=time.process_time()-t)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--external", type=Path, help="Local HC3-ru and WMT23 data folder")
    parser.add_argument("--p6", type=Path, help="P6a JSON directory, with --external")
    run(parser.parse_args())
