"""Reproduce the marginal interval count and inspect the new edits in context."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
from time import process_time

from wassermark.meaning_boundary import bound
from wassermark.meaning_editor import sentences
from wassermark.meaning_native import _span_key, prepare
from wassermark.meaning_structure import edits
from wassermark.meaning_syntax import _TOKEN, _load, parse_session
from wassermark.meaning_text import Edit, words


SETS = {"dev": "combine1710", "wiki-extra": "combine1711", "gazeta": "combine1712"}


def _sites(edits):
    end = count = 0
    for change in sorted(edits, key=lambda x: (x.end, x.start)):
        if change.start >= end:
            count += 1
            end = change.end
    return count


def _context(text, e):
    for off, s in sentences(text):
        if off <= e.start < e.end <= off + len(s):
            before = text[max(0, off - 90) : off]
            after = text[off + len(s) : off + len(s) + 60]
            return (
                before
                + text[off : e.start]
                + "["
                + text[e.start : e.end]
                + " → "
                + e.text
                + "]"
                + text[e.end : off + len(s)]
                + after
            ).replace("\n", " ")
    raise ValueError("Edit outside source sentence")


def _measure(text, raw, models):
    with parse_session():
        parser = _load("ru", (models / "parser").resolve())
        for _, s in sentences(text):
            seq = tuple(_TOKEN.findall(s))
            if 3 <= len(seq) <= 130 and len(s) <= 1500:
                parser.parse(seq)
        started = process_time()
        added = edits(text, models)
        elapsed = process_time() - started
        if added != edits(text, models):
            raise ValueError("Unstable proposal generation")
    base = prepare(text, raw)
    all_edits = prepare(text, raw + added)
    known = {_span_key(text, e) for e in base}
    fresh = [e for e in all_edits if _span_key(text, e) not in known]
    direct = [e for e in fresh if e.kind.startswith("structure-")]
    bits = bound(text, base)
    delta = bound(text, all_edits) - bits
    n = len(words(text))
    record = dict(
        words=n,
        proposed=len(added),
        new=len(direct),
        composite=len(fresh) - len(direct),
        base_sites=_sites(base),
        sites=_sites(all_edits) - _sites(base),
        base_bits=round(bits, 5),
        gain_bits=round(delta, 5),
        gain_per_1000=round(1000 * delta / n, 5),
        kinds=dict(Counter(e.kind for e in direct)),
        extra_cpu_ms=round(elapsed * 1000, 3),
    )
    return record, fresh, base, all_edits


def summary(rows):
    v = [r["gain_per_1000"] for r in rows]
    return dict(
        articles=len(rows),
        words=sum(r["words"] for r in rows),
        new=sum(r["new"] for r in rows),
        composite=sum(r["composite"] for r in rows),
        extra_sites=sum(r["sites"] for r in rows),
        no_gain=v.count(0),
        mean_per_1000=round(mean(v), 4),
        median_per_1000=round(median(v), 4),
        min_per_1000=min(v),
        max_per_1000=max(v),
        median_cpu_ms=round(median(r["extra_cpu_ms"] for r in rows), 3),
        kinds=dict(sum((Counter(r["kinds"]) for r in rows), Counter())),
    )


def run(root, sets, review):
    rows, out, pairs = [], {}, []
    for group in sets:
        subset = []
        for i, d in enumerate(map(json.loads, (root / f"{group}.jsonl").read_text().splitlines())):
            path = root / SETS[group] / f"{d['id']}.bank"
            pools = json.loads(path.read_text())
            raw = [Edit(**e) for pool in pools.values() for e in pool]
            if any(e.kind.startswith("structure-") for e in raw):
                raise ValueError("Expected banks before S176")
            result, fresh, _, _ = _measure(d["text"], raw, root / "release")
            subset.append(dict(group=group, index=i, **result))
            for e in fresh:
                item = f"{group}.{i} {e.start} {e.kind} {_context(d['text'], e)}"
                pairs.append(item)
        rows.extend(subset)
        out[group] = summary(subset)
        print(group, out[group], flush=True)
    if review:
        review.write_text("".join(f"{i:04d} {s}\n" for i, s in enumerate(pairs)))
    print("All", summary(rows))
    return dict(groups=out, total=summary(rows), articles=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--review", type=Path)
    p.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    args = p.parse_args()
    result = run(args.root, args.sets, args.review)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
