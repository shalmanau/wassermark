"""Generate a small number of extra candidates without consulting a payload."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

from research.holdout198.cache import fetch
from research.landmark214.live import load
from research.landmark214.walks import next_parts
from research.mixtures212.probe import article
from wassermark.meaning_editor import sentences
from wassermark.meaning_native import prepare, safe_bank, preserve_speech
from wassermark.meaning_text import Edit, words
from wassermark.meaning_reviewcost import ReviewCost


def render(s, a, ops):
    for e in reversed(ops):
        s = s[: e.start - a] + e.text + s[e.end - a :]
    return s


def enrich(doc, bank):
    text = doc["text"]
    groups = defaultdict(list)
    starts = [r["start"] for r in doc["rows"]]
    for e in bank:
        j = bisect_right(starts, e.start) - 1
        if j < 0:
            continue
        row = doc["rows"][j]
        s = row["values"][0]["text"]
        if e.end <= starts[j] + len(s):
            groups[j].append(e)
    price = ReviewCost(text)
    probes = []
    kept = []
    eligible = set(bank)
    for j, row in enumerate(doc["rows"]):
        a = starts[j]
        s = row["values"][0]["text"]
        prior = [
            v for v in row["values"] if not v["edit"] or Edit(**v["edit"]) in eligible
        ]
        seen = {v["text"] for v in prior}
        old = len({v["after"] for v in prior})
        ops = sorted(groups[j], key=lambda e: (e.start, e.end, e.cost, e.text))
        moves = [(e,) for e in ops] + [
            (e, f)
            for e, f in combinations(ops, 2)
            if f.start > e.end and len(words(text[e.end : f.start])) >= 2
        ]
        n = 0
        for edits in sorted(moves, key=lambda g: price.price(g)):
            updated = render(s, a, edits)
            if updated in seen or list(sentences(updated)) != [(0, updated)]:
                continue
            seen.add(updated)
            cost = price.price(edits)
            probes.append(
                (
                    (old + n) * (1 + cost / 12),
                    j,
                    dict(
                        text=updated,
                        cost=cost,
                        edit=asdict(Edit(a, a + len(s), updated, cost, "group")),
                        ops=[asdict(e) for e in edits],
                    ),
                )
            )
            n += 1
            if n == 4:
                break
        kept.append(dict(start=a, values=prior.copy(), old=len(prior)))
    for _, j, c in sorted(probes, key=lambda t: t[:2])[:24]:
        kept[j]["values"].append(c)
    return dict(doc, rows=kept)


def run(root, archive, data, out, model, tokenizer, start, stop):
    out.mkdir(exist_ok=True, parents=True)
    F = load(model, tokenizer)
    seen = {}

    def add(s, t):
        s = " ".join(s.split())
        assert s not in seen or seen[s] == t
        seen[s] = t

    tick = perf_counter()
    for i in range(start, stop):
        doc = article(root, i)
        original = doc["text"]
        raw, _ = fetch(data / "cache" / "1000" / (doc["id"] + ".json"), original)
        bank = preserve_speech(original, safe_bank(original, prepare(original, raw)))
        enriched = enrich(doc, bank)
        dest = out / f"{i}.jsonl"
        parent = archive / f"{i // 5 * 5}.jsonl"
        for p in (dest, parent, archive / f"more{i}.jsonl"):
            if p.exists():
                for line in p.read_bytes().split(b"\n")[:-1]:
                    add(*json.loads(line))
        for row in doc["rows"]:
            for v in row["values"]:
                add(v["text"], v["after"])
        new = [v for row in enriched["rows"] for v in row["values"][row["old"] :]]
        reached = {" ".join(v["text"].split()) for v in new}
        calls = 0
        with dest.open("a") as f:
            for depth in range(10):
                for s in sorted(reached - set(seen)):
                    t = F(s)
                    add(s, t)
                    print(json.dumps([s, t], ensure_ascii=False), file=f, flush=True)
                    calls += 1
                reached = {c for s in reached for c in next_parts(seen[s])}
        for v in new:
            v["after"] = seen[" ".join(v["text"].split())]
        (out / f"{i}.json").write_text(json.dumps(enriched, ensure_ascii=False))
        print(i, len(new), calls, round(perf_counter() - tick), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "archive", "data", "out", "model", "tokenizer"):
        p.add_argument(k, type=Path)
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    run(**vars(p.parse_args()))
