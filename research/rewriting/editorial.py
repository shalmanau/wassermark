"""One fixed equivalent sentence at a time, then all sentences, per HUMAN_PLAN."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from wassermark.word_payload import WordPayload
from wassermark.wordcode import words
from research.word_payload.pilot import CASES, SEEDS, source
from .evaluate import distance

FROZEN = "c490534f506eea48a70b44cfa6f352e055792e07a77dd605cc295845b4cb8aa7"
PROFILES = (("one", .01), ("one", .001), ("guard", .001), ("two", .001))


def rewritten():
    src = Path(__file__).with_name("sky_rewrite.json").read_bytes()
    if hashlib.sha256(src).hexdigest() != FROZEN:
        raise ValueError("the locked alternatives changed")
    return json.loads(src)


def render(parts, marked):
    sentences = []
    pos = 0
    for s in parts:
        pieces = []
        for p in s:
            pieces.append((p.other if pos in marked.changed else p.first).strip())
            pos += 1
        sentences.append(" ".join(filter(None, pieces)))
    assert " ".join(sentences) == marked.text
    return sentences


def difference(old, new):
    # Equal prefixes and suffixes can be trimmed for Levenshtein distance.
    a, b = words(old), words(new)
    l, r = Counter(a), Counter(b)
    return distance(a, b), max((l-r).total(), (r-l).total())


def observations(reader, written, src, alternatives, bits, value):
    rows = []
    before = render(src, written)
    assert len(before) == len(alternatives) == 21
    for i, (a, b) in enumerate(zip(before, alternatives, strict=True)):
        after = before.copy()
        after[i] = b
        rows.append((" ".join(after), difference(a, b)))
    full = " ".join(alternatives)
    rows.append((full, difference(written.text, full)))
    for i, (t, (lex, multiset)) in enumerate(rows):
        result = reader.decode(t)
        outcome = ("silent" if not result.detected else
                   "right" if (result.bits, result.value) == (bits, value) else "wrong")
        yield (i+1, hashlib.sha256(t.encode()).digest(), lex, multiset, outcome)


def summary(rows):
    counts = Counter(r[4] for r in rows)
    return dict(n=len(rows), unique=len({r[1] for r in rows}),
                right=counts["right"], wrong=counts["wrong"], silent=counts["silent"],
                mean_lev=mean(r[2] for r in rows), mean_bag=mean(r[3] for r in rows),
                min_bag=min(r[3] for r in rows), max_bag=max(r[3] for r in rows))


def run(out):
    src = source()
    parts = [p for s in src for p in s]
    alts = rewritten()
    results = {}
    for mode, alpha in PROFILES:
        group = results[f"{mode}-{alpha}"] = {}
        for seed in SEEDS:
            key = np.random.default_rng([72819, seed]).bytes(37 if mode == "one" else 39)
            reader = WordPayload(key, protection=mode, alpha=alpha)
            prep = reader.prepare(parts)
            for bits, value in CASES:
                marked = prep.encode(value, bits=bits)
                if marked is not None:
                    group[seed, bits, value] = list(observations(
                        reader, marked, src, alts, bits, value))
    assert [len(g) for g in results.values()] == [27, 23, 18, 22]
    report = {}
    for key, group in results.items():
        one = [r for obs in group.values() for r in obs[:-1]]
        report[key] = dict(tried=len(SEEDS)*len(CASES), written=len(group), single=summary(one),
            entire=summary([obs[-1] for obs in group.values()]),
            sentences=[summary([obs[i] for obs in group.values()]) for i in range(len(src))],
            payload={str(b): summary([r for k, obs in group.items()
                            if k[1] == b for r in obs[:-1]]) for b in (0, 8, 16)})
        print(key, report[key]["single"], report[key]["entire"])
    base = results["one-0.01"]
    strong = results["two-0.001"]
    assert strong.keys() <= base.keys()
    pairs = [(r, s) for k in strong for r, s in zip(base[k][:-1], strong[k][:-1], strict=True)]
    common = dict(one=summary([r for r, _ in pairs]), two=summary([s for _, s in pairs]),
                  agreement=Counter(r[-1]+"-"+s[-1] for r, s in pairs))
    print("common", common)
    out.write_text(json.dumps(dict(plan_sha256=FROZEN, results=report, common=common),
                              indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
