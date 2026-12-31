"""Find boundary-attested proposals excluded by the current v3 filter."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from research.meaning_attested.documents import documents
from research.meaning_dense.audit import check, choose, sentence
from wassermark import meaning_substitute as sub
from wassermark.meaning_native import _span_key, prepare
from wassermark.meaning_text import Edit


def review(output, name, contexts, graded):
    sheet = "".join(f"{n:04d} {s}\n" for n, s in enumerate(contexts))
    (output / (name + ".txt")).write_text(sheet, encoding="utf-8")
    check(
        Path(__file__).with_name(name + ".tsv"),
        sha256(sheet.encode()).hexdigest(),
        graded,
    )


def rare(root, output):
    """Diagnostic only. Score low-rated edges using both learned filters."""
    output.mkdir(parents=True, exist_ok=True)
    models = root / "release"
    bank, graph = sub._load(models), sub._models(models).graph
    count = Counter()
    proposals = []
    try:
        for _, _, _, text, old in documents(root):
            base = prepare(text, old, compose=False)
            known = {_span_key(text, e) for e in base}
            for op in sub._options(text, bank, graph, floor=-100):
                if op.edge.trust >= 1.5:
                    continue
                count["raw"] += 1
                edit = Edit(op.start, op.end, op.new, 1.0, "rare")
                if _span_key(text, edit) in known:
                    continue
                count["fresh"] += 1
                ctx = sub._context(bank, op)
                if min(c[-1] for c in ctx) < 2:
                    continue
                count["attested"] += 1
                if not sub._compatible(bank, op, graph, unrated=True):
                    continue
                count["compatible"] += 1
                rated = sub._risk(bank, graph, op, ctx)
                blind = sub._risk(bank, graph, op, ctx, unrated=True)
                count["blind"] += int(blind >= 0.70)
                count["both"] += int(min(rated, blind) >= 0.70)
                # Permute the full eligible stream before the final score cut.
                proposals.append(
                    sentence(text, edit) if min(rated, blind) >= 0.70 else None
                )
    finally:
        graph.parse.cache_clear()
    Random(17501).shuffle(proposals)
    kept = [s for s in proposals if s is not None]
    print(count)
    review(output, "rare", kept, len(kept))


def probe(root, output):
    output.mkdir(parents=True, exist_ok=True)
    models = root / "release"
    bank, graph = sub._load(models), sub._models(models).graph
    count, pairs = Counter(), Counter()
    proposals, diagnostic = [], []
    for group, index, _, text, old in documents(root):
        base = prepare(text, old, compose=False)
        known = {_span_key(text, e) for e in base}
        new = {}
        for op in sub._options(text, bank, graph, floor=1.5):
            edit = Edit(op.start, op.end, op.new, 1, "probe")
            key = _span_key(text, edit)
            if key in known or not sub._safe(op, graph):
                continue
            ctx = sub._context(bank, op)
            proba = sub._risk(bank, graph, op, ctx)
            pair = " → ".join(sub._key(op))
            a, b = [v[-1] for v in ctx]
            info = [
                group,
                index,
                op.start,
                op.old,
                op.new,
                pair,
                round(op.edge.trust, 2),
                round(proba, 3),
                a,
                b,
            ]
            diagnostic.append(info)
            if proba >= 0.4 and min(a, b) >= 2:
                new[key] = edit, info
        extra = prepare(text, [v[0] for v in new.values()], compose=False)
        count["variants"] += len(extra)
        count["sites"] += len(choose(list(base) + list(extra))) - len(choose(base))
        for edit in extra:
            info = new[_span_key(text, edit)][1]
            pairs[info[5]] += 1
            proposals.append([info, sentence(text, edit)])
    for name, rows in [("diagnostic", diagnostic), ("proposals", proposals)]:
        Random(17501).shuffle(rows)
        (output / (name + ".jsonl")).write_text(
            "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in rows)
        )
    # The high error rate ended this review after the first 100 rows.
    review(output, "probe", [s for _, s in proposals], 100)
    print(count, len(diagnostic))
    print(pairs.most_common())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--rare", action="store_true")
    args = cli.parse_args()
    (rare if args.rare else probe)(args.root, args.output)
