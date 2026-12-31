"""Measure incremental sites, render complete articles and shuffle review contexts.

The inputs are existing S154 *development* articles and banks. No other split
is discovered by glob or accepted as a command-line option.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import random
from statistics import mean, median
from time import process_time

from wassermark import meaning_dense, meaning_native
from wassermark.meaning_boundary import bound
from wassermark.meaning_editor import sentences
from wassermark.meaning_syntax import parse_session
from wassermark.meaning_text import Edit, apply, words

SPLITS = (("dev", "v4", 18, 18), ("wiki-extra", "wiki-a", 24, 36), ("gazeta", "news-a", 16, 24))
SEED = 16001


def documents(root, reserved=False):
    for group, bank, limit, n in SPLITS:
        start, stop = (limit, n) if reserved else (0, limit)
        if start == stop:
            continue
        with (root / f"{group}.jsonl").open(encoding="utf-8") as file:
            for i, line in enumerate(islice(file, start, stop), start + 1):
                doc = json.loads(line)
                path = root / bank / (str(doc["id"]) + ".bank")
                data = json.loads(path.read_text(encoding="utf-8"))
                old = [Edit(**e) for pool in data.values() for e in pool]
                if any(e.kind.startswith("dense-") for e in old):
                    raise ValueError(f"{path} already contains S160")
                yield group, i, doc["text"], old


def choose(edits):
    """Earliest finish gives maximum cardinality for unweighted intervals."""
    picked = []
    end = 0
    for e in sorted(edits, key=lambda x: (x.end, x.start, x.cost, x.text)):
        if e.start >= end:
            picked.append(e)
            end = e.end
    return picked


@dataclass(frozen=True)
class Stats:
    length: int
    raw: int
    fresh: int
    picked: int
    old_sites: int
    gain_sites: int
    old_bound: float
    gain_bound: float
    initial_cpu: float
    extra_cpu: float


def measure(text, old, models):
    with parse_session():
        start = process_time()
        added = meaning_dense.edits(text, models)
        second = process_time()
        shared = meaning_dense.edits(text, models)
        end = process_time()
        if shared != added:
            raise ValueError("Inconsistent options with shared parses")
    original = meaning_native.prepare(text, old)
    merged = meaning_native.prepare(text, old + added)
    direct = meaning_native.prepare(text, added, compose=False)
    known = {meaning_native._span_key(text, e) for e in original}
    fresh = [e for e in direct if meaning_native._span_key(text, e) not in known]
    before = bound(text, original)
    sites = len(choose(original))
    chosen = choose(fresh)
    stats = Stats(
        len(words(text)),
        len(added),
        len(fresh),
        len(chosen),
        sites,
        len(choose(merged)) - sites,
        before,
        bound(text, merged) - before,
        second - start,
        end - second,
    )
    return stats, fresh, apply(text, chosen)


def sentence(text, e):
    for off, s in sentences(text):
        if off <= e.start and e.end <= off + len(s):
            p, q = e.start - off, e.end - off
            return s[:p] + "[" + s[p:q] + " → " + e.text + "]" + s[q:]
    raise ValueError("Edit spans multiple sentences")


def render(rows):
    items = list(rows)
    random.Random(SEED).shuffle(items)
    sheet = "".join(f"{i:03d} {s}\n" for i, (*_, s) in enumerate(items))
    key = "".join(f"{i:03d}\t{d}\t{j}\t{k}\t{p}\n" for i, (d, j, k, p, _) in enumerate(items))
    return sheet, key


def check(path, digest, n):
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != digest:
        raise ValueError("Review sheet has changed")
    scores = []
    for line in lines[1:]:
        if line.startswith("#") or not line:
            continue
        offset, block = line.split()
        if int(offset) != len(scores) or set(block) - set("012"):
            raise ValueError("Unexpected scores")
        scores.extend(block)
    if len(scores) != n:
        raise ValueError("Incomplete review")
    print("Scores", Counter(scores), f"strict {scores.count('2')}/{n}")


def run(root, output, reserved=False, grades=None):
    output.mkdir(exist_ok=True, parents=True)
    records = defaultdict(list)
    contexts = []
    full = []
    names = [v.name for v in fields(Stats)]
    tabular = ["\t".join(["split", "index"] + names)]
    for d, i, text, old in documents(root, reserved):
        stats, fresh, rewritten = measure(text, old, root / "runtime")
        records[d].append(stats)
        tabular.append("\t".join([d, str(i)] + [str(round(getattr(stats, n), 5)) for n in names]))
        contexts.extend((d, i, e.kind, e.start, sentence(text, e)) for e in fresh)
        full.append(rewritten)
    total = sum(map(len, records.values()))
    if total != (20 if reserved else 58):
        raise ValueError("Incorrect development split")
    sheet, key = render(contexts)
    random.Random(SEED + 1).shuffle(full)
    digest = sha256(sheet.encode("utf-8")).hexdigest()
    for name, value in (
        ("sheet.txt", sheet),
        ("key.tsv", key),
        ("results.tsv", "\n".join(tabular) + "\n"),
    ):
        (output / name).write_text(value, encoding="utf-8")
    for n, text in enumerate(full):
        (output / f"article-{n:02d}.txt").write_text(text, encoding="utf-8")
    print("Review SHA-256", digest)
    print("split n", *names)
    records["combined"] = [v for group in records.values() for v in group]
    for group, rows in records.items():
        print(group, len(rows), *(round(mean(getattr(v, k) for v in rows), 3) for k in names))
        print(
            "  per 1000 words",
            round(1000 * sum(v.gain_sites for v in rows) / sum(v.length for v in rows), 3),
            "gains",
            sorted(Counter(v.gain_sites for v in rows).items()),
        )
        print(
            "  median CPU ms",
            *(
                round(1000 * median(getattr(v, s) for v in rows), 2)
                for s in ("initial_cpu", "extra_cpu")
            ),
        )
    if grades:
        check(grades, digest, len(contexts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--reserved", action="store_true")
    cli.add_argument("--grades", type=Path)
    args = cli.parse_args()
    run(args.root, args.output, args.reserved, args.grades)
