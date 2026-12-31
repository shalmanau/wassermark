"""Paired development ablation with the standard four-byte S154 load."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from research.meaning_dense.audit import SPLITS, documents, render, sentence
from research.meaning_native.experiment import Receiver, trials
from wassermark import meaning_dense, meaning_native
from wassermark.meaning_text import apply


def run(root, output):
    output.mkdir(exist_ok=True, parents=True)
    ids = {}
    for group, _, _, n in SPLITS:
        with (root / f"{group}.jsonl").open(encoding="utf-8") as file:
            for i, line in zip(range(1, n + 1), file, strict=True):
                ids[group, i] = json.loads(line)["id"]
    details = []
    composite = []
    actual = []
    receiver = Receiver()
    try:
        for reserved in (False, True):
            for d, i, t, old in documents(root, reserved):
                _, message = next(trials(ids[d, i]))
                extra = meaning_dense.edits(t, root / "runtime")
                base = meaning_native.prepare(t, old)
                plus = meaning_native.prepare(t, old + extra)
                known = {meaning_native._span_key(t, e) for e in base}
                novel = [e for e in plus if meaning_native._span_key(t, e) not in known]
                for e in novel:
                    if e.kind in {"adjacent", "inside"}:
                        composite.append((d, i, e.kind, e.start, sentence(t, e)))
                row = {"group": d, "index": i}
                for name, pool in (("base", base), ("plus", plus)):
                    packet = meaning_native.write(t, message, pool)
                    row[name] = None
                    if not packet:
                        continue
                    if apply(t, packet.edits) != packet.text:
                        raise ValueError("Non-reproducible edits")
                    read = receiver.verify(packet.text, message)
                    picked = [e for e in packet.edits if e in novel]
                    row[name] = {
                        "copy": read["copy"]["exact"],
                        "retyped": read["retyped"]["exact"],
                        "wrong": read["copy"]["wrong"] or read["retyped"]["wrong"],
                        "edits": len(packet.edits),
                        "kinds": Counter(e.kind for e in picked),
                    }
                    if name == "plus":
                        chosen = packet.edits
                        for e in picked:
                            old_sentence = sentence(t, e)
                            marker = old_sentence.find("[" + t[e.start : e.end] + " → ")
                            if marker < 0:
                                raise ValueError("Missing review marker")
                            a = e.start - marker
                            b = a + len(old_sentence) - len(e.text) - 5
                            surrounding = [f for f in chosen if f.start >= a and f.end <= b]
                            final = apply(t, surrounding)
                            after = final[
                                a : b + sum(len(f.text) - f.end + f.start for f in surrounding)
                            ]
                            actual.append((d, i, e.kind, e.start, old_sentence + "\n    " + after))
                flags = [bool(row[k] and row[k]["copy"]) for k in ("base", "plus")]
                print(d, i, *map(int, flags), len(novel), flush=True)
                details.append(row)
    finally:
        receiver.close()
    for name, rows in [("composed", composite), ("chosen", actual)]:
        sheet, key = render(rows)
        (output / (name + ".txt")).write_text(sheet, encoding="utf-8")
        (output / (name + ".tsv")).write_text(key, encoding="utf-8")
    (output / "scores.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Extra composites and selected changes", len(composite), len(actual))
    for group in [d[0] for d in SPLITS] + ["all"]:
        docs = [r for r in details if group in (r["group"], "all")]
        print(
            group,
            Counter(tuple(bool(r[k] and r[k]["copy"]) for k in ("base", "plus")) for r in docs),
        )
        for k in ("base", "plus"):
            successes = [r[k] for r in docs if r[k] is not None]
            print(
                k,
                "retyped",
                sum(v["retyped"] for v in successes),
                "wrong",
                sum(v["wrong"] for v in successes),
                "used",
                sum(bool(v["kinds"]) for v in successes),
                "edits",
                sum(v["edits"] for v in successes),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.root, args.output)
