"""Paired coordination ablation on supplied development texts and old raw banks.

Use the same writer, receiver and non-coordination proposals on both sides.
Any review text goes only to an explicit local directory.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from research.meaning_native.experiment import Receiver, trials
from wassermark.meaning_boundary import bound
from wassermark.meaning_editor import sentences
from wassermark.meaning_flex import edits
from wassermark.meaning_native import prepare, write
from wassermark.meaning_text import Edit, apply, words


def _group(e):
    return e.kind.startswith("flex-group-")


def _key(e):
    return e.start, e.end, e.text


def _sites(options):
    """Connected components of the interval overlap graph."""
    sites = []
    for e in sorted(options, key=_key):
        if not sites or e.start >= sites[-1][1]:
            sites.append([e.start, e.end, [e]])
        else:
            sites[-1][1] = max(sites[-1][1], e.end)
            sites[-1][2].append(e)
    return sites


def _independent(options):
    """Maximum number of disjoint character intervals."""
    count = end = 0
    for e in sorted(options, key=lambda x: x.end):
        if e.start >= end:
            end = e.end
            count += 1
    return count


def _delivery(text, bank, message, receiver, selected):
    packet = write(text, message, bank)
    if packet is None:
        return {"exact": 0, "retyped": 0, "refused": 1, "wrong": 0, "selected": 0}
    assert packet.text == apply(text, packet.edits)
    selected.update(_key(e) for e in packet.edits if _group(e))
    read = receiver.verify(packet.text, message)
    return {
        "exact": int(read["copy"]["exact"]),
        "retyped": int(read["retyped"]["exact"]),
        "refused": 0,
        "wrong": int(read["copy"]["wrong"]),
        "selected": sum(_group(e) for e in packet.edits),
    }


def pools(row, models, folder):
    did, text = row["id"], row["text"]
    data = json.loads((folder / f"{did}.bank").read_text())
    old = [Edit(**e) for pool in data.values() for e in pool]
    plain = [e for e in old if not _group(e)]
    before = [e for e in old if _group(e)]
    after = [e for e in edits(text, models) if _group(e)]
    old_keys = {_key(e) for e in before}
    kept = [e for e in after if _key(e) in old_keys]
    return plain, (("original", before), ("retained", kept), ("expanded", after))


def _article(row, models, folder, receiver, local):
    did, text = row["id"], row["text"]
    plain, arms = pools(row, models, folder)
    plain_bits = bound(text, prepare(text, plain))
    name, message = next(trials(did))
    assert name == "raw0"
    result = {"id": did, "words": len(words(text))}
    old_prepared = None
    for arm, pool in arms:
        group = prepare(text, pool, compose=False)
        bank = prepare(text, plain + pool)
        sites = _sites(group)
        total = bound(text, bank)
        metrics = {
            "options": len(group),
            "sites": len(sites),
            "disjoint": _independent(group),
            "B_group": bound(text, group),
            "B_total": total,
            "B_gain": total - plain_bits,
        }
        selected = set()
        if receiver:
            metrics.update(_delivery(text, bank, message, receiver, selected))
        result[arm] = metrics
        if arm == "original":
            old_prepared = {_key(e) for e in group}
        if arm != "expanded":
            continue
        assert len({_key(e) for e in group}) == len(group)
        for a, b, options in sites:
            off, s = next((i, s) for i, s in sentences(text) if i <= a < b <= i + len(s))
            variants = []
            for e in options:
                source = text[e.start : e.end]
                assert words(source) != words(e.text)
                assert Counter(words(source)) == Counter(words(e.text))
                assert Counter(c for c in source if not c.isalnum()) == Counter(
                    c for c in e.text if not c.isalnum()
                )
                if _key(e) not in old_prepared:
                    variants.append(text[a : e.start] + e.text + text[e.end : b])
            if local:
                line = {
                    "id": did,
                    "start": a,
                    "end": b,
                    "n": len(options),
                    "kind": options[0].kind,
                    "new": variants,
                    "selected": [e.text for e in options if _key(e) in selected],
                    "source": s[: a - off] + "[" + text[a:b] + "]" + s[b - off :],
                }
                print(json.dumps(line, ensure_ascii=False), file=local)
    return result


def _summary(rows):
    summary = {"documents": len(rows), "words": sum(r["words"] for r in rows)}
    for arm in ("original", "retained", "expanded"):
        summary[arm] = {key: round(sum(r[arm][key] for r in rows), 5) for key in rows[0][arm]}
    return summary


def evaluate(args):
    rows = []
    datasets = []
    receiver = Receiver() if args.write else None
    local = args.review.open("w", encoding="utf-8") if args.review else None
    try:
        for path, bank in args.data:
            inputs = path.read_bytes()
            part = []
            for line in inputs.splitlines():
                result = _article(json.loads(line), args.models, bank, receiver, local)
                part.append(result)
                print(path.name, result["id"], round(result["expanded"]["B_group"], 2), flush=True)
            rows.extend(part)
            datasets.append({"sha256": hashlib.sha256(inputs).hexdigest(), **_summary(part)})
    finally:
        if local:
            local.close()
        if receiver:
            receiver.close()
    for row in rows:
        for arm in ("original", "retained", "expanded"):
            row[arm] = {k: round(v, 8) for k, v in row[arm].items()}
    output = {"datasets": datasets, "all": _summary(rows), "rows": rows}
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(output["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--data", nargs=2, action="append", type=Path, required=True, metavar=("JSONL", "BANK")
    )
    p.add_argument("--review", type=Path)
    p.add_argument("--write", action="store_true")
    evaluate(p.parse_args())
