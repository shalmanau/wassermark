"""Reproduce the writer-side S154 grammar census. No model downloads or API calls."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import time

from wassermark.meaning_boundary import SEED, WIDTH, _Profile, _pieces, columns
from wassermark.meaning_editor import Editor
from wassermark.meaning_forms import edits
from wassermark.meaning_select import capacity
from wassermark.meaning_style import surface
from wassermark.meaning_syntax import _load, _morphology, parse_session
from wassermark.meaning_text import words


CALENDAR = {
    "forms-year-case",
    "forms-year-full",
    "forms-century",
    "forms-period",
    "forms-elliptic",
    "forms-copula",
    "forms-count",
}


def unique(text, proposals):
    """Deduplicate identical edited texts, even if span widths differ."""
    best = {}
    for e in sorted(
        proposals, key=lambda x: (x.cost, x.end - x.start, x.start, x.kind)
    ):
        emitted = text[: e.start] + e.text + text[e.end :]
        best.setdefault(emitted, e)
    return list(best.values())


def census(profile, proposals):
    choices, _ = columns(profile, proposals, WIDTH)
    # Earliest finish maximises the number of disjoint original word ranges.
    right = -1
    independent = 0
    for c in sorted(choices, key=lambda x: (x.end, x.start)):
        if c.start >= right:
            independent += 1
            right = c.end
    return independent, round(capacity(choices), 4)


def run(data, folder, audit=None):
    f = folder.resolve()
    editor = Editor(f)
    _load("ru", f / "parser")
    _morphology()
    rows = []
    kinds = Counter()
    seen = set()
    for line in data.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        did, text = row["id"], row["text"]
        if did in seen:
            raise ValueError(f"duplicate id {did!r}")
        seen.add(did)
        with parse_session():
            t0 = time.perf_counter()
            generated = edits(text, f)
            elapsed = time.perf_counter() - t0
            generated = unique(text, generated)
            old = surface(text, editor.fast_edits(text, time.monotonic() + 300))
            old = unique(text, old)
        kinds.update(x.kind for x in generated)
        if audit is not None:
            for e in sorted(generated, key=lambda e: (e.start, e.end, e.cost, e.text)):
                record = {
                    "id": did,
                    "kind": e.kind,
                    "start": e.start,
                    "end": e.end,
                    "cost": e.cost,
                    "left": text[max(e.start - 66, 0) : e.start],
                    "before": text[e.start : e.end],
                    "after": e.text,
                    "right": text[e.end : e.end + 66],
                }
                print(json.dumps(record, ensure_ascii=False), file=audit)
        profile = _Profile(_pieces(text), False, SEED)
        numeric_free = [e for e in generated if e.kind not in CALENDAR]
        merged = unique(text, [*old, *generated])
        item = {
            "id": did,
            "words": len(words(text)),
            "proposals": len(generated),
            "seconds_warm_parser": round(elapsed, 4),
            "duplicates_with_s96": len(old) + len(generated) - len(merged),
        }
        for label, candidates in (
            ("s96_fast", old),
            ("forms", generated),
            ("forms_without_dates_or_counts", numeric_free),
            ("combined", merged),
        ):
            n, bits = census(profile, candidates)
            item[label + "_positions"] = n
            item[label + "_log2_paths"] = bits
        rows.append(item)
    if not rows:
        raise ValueError("empty input")
    return {
        "input_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "n": len(rows),
        "kinds": dict(sorted(kinds.items())),
        "medians": {
            key: round(median(row[key] for row in rows), 4)
            for key in rows[0]
            if key != "id"
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="JSONL with id and text")
    parser.add_argument(
        "runtime", type=Path, help="prepared local S87 runtime directory"
    )
    parser.add_argument(
        "--audit", type=Path, help="optional private JSONL with source snippets"
    )
    args = parser.parse_args()
    if args.audit:
        with args.audit.open("x", encoding="utf-8") as audit:
            result = run(args.data, args.runtime, audit)
    else:
        result = run(args.data, args.runtime)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
