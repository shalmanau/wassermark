"""One fixed raw0 message per article, checked by a separate text-only reader."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from research.meaning_native.experiment import Receiver, trials
from research.meaning_structure.probe import SETS, _context, _measure, summary
from wassermark.meaning_native import _span_key, write
from wassermark.meaning_text import Edit, apply


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _versions():
    files = [
        Path(module.__file__)
        for name, module in sys.modules.copy().items()
        if name.startswith("wassermark.meaning_")
    ]
    files.extend(
        Path(name)
        for name in (
            "research/meaning_native/experiment.py",
            "research/meaning_native/blind.py",
            "research/meaning_structure/probe.py",
            "research/meaning_structure/transfer.py",
        )
    )
    return {f.name: _digest(f.read_bytes()) for f in sorted(files)}


def _trial(receiver, t, msg, bank):
    q = write(t, msg, bank)
    if not q:
        return None, dict(copy=False, retyped=False, wrong=0, protected=False, selected=0)
    if apply(t, q.edits) != q.text:
        raise ValueError("Selected edits have different output")
    verified = receiver.verify(q.text, msg)
    return q, dict(
        copy=verified["copy"]["exact"],
        retyped=verified["retyped"]["exact"],
        wrong=sum(verified[k]["wrong"] for k in ("copy", "retyped")),
        protected=q.protected,
        selected=len(q.edits),
    )


def _review(t, q, new, stream, key):
    used = []
    if not q:
        return used
    delta = 0
    for e in sorted(q.edits, key=lambda x: x.start):
        if _span_key(t, e) in new:
            used.append(e.kind)
            a = e.start + delta
            b = a + len(e.text)
            if q.text[a:b] != e.text:
                raise ValueError("Selected span mismatch")
            realized = q.text[max(0, a - 175) : a] + "[" + e.text + "]" + q.text[b : b + 175]
            print(key, e.kind, realized.replace("\n", " "), file=stream)
        delta += len(e.text) - (e.end - e.start)
    return used


def _summary(rows):
    report = summary(rows)
    for side in ("base", "plus"):
        report[side] = {k: sum(r[side][k] for r in rows) for k in rows[0][side]}
    return dict(
        report,
        changed_banks=sum(r["changed_bank"] for r in rows),
        changed_outputs=sum(r["changed_output"] for r in rows),
        wins=sum(r["plus"]["copy"] and not r["base"]["copy"] for r in rows),
        losses=sum(r["base"]["copy"] and not r["plus"]["copy"] for r in rows),
        applied_articles=sum(bool(r["used"]) for r in rows),
        applied=dict(Counter(k for r in rows for k in r["used"])),
    )


def run(root, review):
    initial = _versions()
    receiver = Receiver()
    rows = []
    groups = {}
    sources = {}
    try:
        for group, folder in SETS.items():
            subgroup = []
            data = (root / f"{group}.jsonl").read_bytes()
            banks = hashlib.sha256()
            for index, doc in enumerate(map(json.loads, data.splitlines())):
                raw = (root / folder / f"{doc['id']}.bank").read_bytes()
                banks.update(raw)
                pool = [Edit(**e) for v in json.loads(raw).values() for e in v]
                if any(e.kind.startswith("structure-") for e in pool):
                    raise ValueError("S176 edits in baseline")
                t = doc["text"]
                stats, fresh, base, plus = _measure(t, pool, root / "release")
                key = f"{group}.{index}"
                for e in fresh:
                    print(key, e.kind, _context(t, e), file=review)
                name, msg = next(trials(doc["id"]))
                assert name == "raw0"
                q, a = _trial(receiver, t, msg, base)
                r, b = (q, a) if base == plus else _trial(receiver, t, msg, plus)
                used = _review(t, r, {_span_key(t, e) for e in fresh}, review, "ACTUAL " + key)
                subgroup.append(
                    dict(
                        group=group,
                        index=index,
                        **stats,
                        base=a,
                        plus=b,
                        changed_bank=base != plus,
                        changed_output=(q and q.text) != (r and r.text),
                        used=used,
                    )
                )
                print(key, stats["new"], a["copy"], b["copy"], used, flush=True)
            rows.extend(subgroup)
            sources[group] = dict(source=_digest(data), banks=banks.hexdigest())
            groups[group] = _summary(subgroup)
            print(group, groups[group], flush=True)
    finally:
        receiver.close()
    end = _versions()
    changed = [name for name, v in initial.items() if end.get(name) != v]
    return dict(
        trial="raw0",
        versions=initial,
        changed_files=changed,
        inputs=sources,
        total=_summary(rows),
        groups=groups,
        articles=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("review", type=Path)
    args = p.parse_args()
    with args.review.open("w") as stream:
        result = run(args.root, stream)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("All", result["total"], "Changed", result["changed_files"])
