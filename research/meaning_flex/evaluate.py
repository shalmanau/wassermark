"""Evaluate the candidate bank on a supplied, ordered Russian JSONL dataset.

Use optional --review for local inspection of full source and edited sentences.
Source text stays out of the metrics file.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, median
import time

from wassermark.meaning_editor import sentences
from wassermark.meaning_flex import edits
from wassermark.meaning_text import estimate, words


def _fingerprint(*items):
    return hashlib.sha256("\0".join(str(s) for s in items).encode("utf-8")).hexdigest()


def _nonoverlap(options):
    """The earliest-finish greedy algorithm maximizes the number of spans."""
    right = total = 0
    for option in sorted(options, key=lambda e: (e.end, e.start)):
        if option.start >= right:
            right = option.end
            total += 1
    return total


def _kind(option):
    return option.kind.split("-")[1]


def _aggregate(rows, key):
    vals = [r[key] for r in rows]
    return {
        "mean": round(mean(vals), 4),
        "median": round(median(vals), 4),
        "min": min(vals),
        "max": max(vals),
        "sum": round(sum(vals), 4),
    }


def run(args):
    with args.dev.open(encoding="utf-8") as fin:
        data = [json.loads(line) for line in fin if line.strip()]
    if not data:
        raise ValueError("No items in input")
    rows = []
    pairs = []
    for item in data:
        text = item["text"]
        start = time.perf_counter()
        generated = edits(text, args.models)
        elapsed = time.perf_counter() - start
        spans = _nonoverlap(generated)
        bound = estimate(text, generated)
        kinds = sorted({_kind(e) for e in generated})
        without_order = [e for e in generated if _kind(e) != "group"]
        rows.append(
            {
                "id": item["id"],
                "sha256": _fingerprint(text),
                "words": len(words(text)),
                "space_separated": len(text.split()),
                "candidates": len(generated),
                "nonoverlap": spans,
                "nonoverlap_per_1000": round(spans * 1000 / max(1, len(words(text))), 4),
                "B_upper_bound": round(bound, 5),
                "B_without_coordination": round(estimate(text, without_order), 5),
                "B_by_family": {
                    kind: round(estimate(text, [e for e in generated if _kind(e) == kind]), 5)
                    for kind in kinds
                },
                "seconds": round(elapsed, 4),
                "types": dict(sorted(Counter(e.kind for e in generated).items())),
            }
        )
        grouped = list(sentences(text))
        seen = set()
        for edit in generated:
            assert 0 <= edit.start < edit.end <= len(text)
            source = text[edit.start : edit.end]
            assert words(edit.text) != words(source)
            assert Counter(words(edit.text)) == Counter(words(source))
            assert (edit.start, edit.end, edit.text) not in seen
            seen.add((edit.start, edit.end, edit.text))
            offset, s = next((i, s) for i, s in grouped if i <= edit.start < edit.end <= i + len(s))
            target = s[: edit.start - offset] + edit.text + s[edit.end - offset :]
            pairs.append(
                {
                    "key": _fingerprint(item["id"], edit.start, edit.end, edit.text)[:16],
                    "id": item["id"],
                    "offset": offset,
                    "start": edit.start,
                    "end": edit.end,
                    "kind": edit.kind,
                    "cost": edit.cost,
                    "source": s,
                    "edited": target,
                }
            )
    metrics = {
        "manifest_sha256": _fingerprint(*[str(r["id"]) + "=" + r["sha256"] for r in rows]),
        "texts": len(rows),
        "distribution": {
            k: _aggregate(rows, k)
            for k in (
                "words",
                "space_separated",
                "candidates",
                "nonoverlap",
                "nonoverlap_per_1000",
                "B_upper_bound",
                "B_without_coordination",
            )
        },
        "cold_seconds": rows[0]["seconds"],
        "warm_seconds": _aggregate(rows[1:], "seconds") if len(rows) > 1 else None,
        "rows": rows,
    }
    args.out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "rows"}, ensure_ascii=False, indent=2))
    if args.review:
        random.Random(args.seed).shuffle(pairs)
        with args.review.open("w", encoding="utf-8") as fout:
            for pair in pairs:
                print(json.dumps(pair, ensure_ascii=False), file=fout)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", required=True, type=Path, help="JSONL records with id and text")
    p.add_argument("--models", required=True, type=Path, help="Path containing parser/")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--review", type=Path)
    p.add_argument("--seed", type=int, default=154031)
    run(p.parse_args())
