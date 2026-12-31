"""Price/robustness frontier on fixed alternatives; never inspect a reserved split."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from research.meaning_native.blind import result
from research.meaning_native.challenge import one, stress
from research.meaning_native.experiment import trials
from research.meaning_native.panels import digest, emit, lines
from wassermark.meaning_native import prepare, write
from wassermark.meaning_text import Edit


def evaluate(root, out):
    saved = []
    panel = root / "panels"
    ids = json.loads((panel / "assignment.json").read_text())["edits"]
    edits = {ids[r["case"]]: r for r in json.loads((panel / "change" / "review.json").read_text())}
    for i, (setname, bankname) in enumerate(
        zip(
            ("dev", "wiki-extra", "gazeta", "holdout"),
            ("combine1710", "combine1711", "combine1712", "auditFinal"),
            strict=True,
        )
    ):
        for row in lines(root / (setname + ".jsonl")):
            did = row["id"]
            original = row["text"]
            msg = dict(trials(did))["raw0"]
            bank = json.loads((root / bankname / (did + ".bank")).read_text())
            options = prepare(original, [Edit(**e) for v in bank.values() for e in v])
            frontier = {}
            best = write(original, msg, options, frontier=frontier, prior=True)
            ref = json.loads((root / ("polish178" + str(i)) / (did + ".record")).read_text())[
                "trials"
            ]["raw0"]
            if not best:
                assert not ref["ok"]
                continue
            assert digest(best.text) == ref["sha256"]
            points = {}
            for method, (price, packet) in frontier.items():

                def test(s):
                    reading = result(s)
                    return bool(reading["status"] == "ok" and reading["value"] == msg)

                assert test(packet.text)
                data = dict(
                    price=price,
                    changes=len(packet.edits),
                    words=sum(test(s) for s in stress(packet.text, did)),
                )
                if did in edits:
                    for mode in ("word", "phrase"):
                        try:
                            changed = one(packet.text, edits[did][mode], mode == "word")
                        except ValueError:
                            continue
                        data[mode] = test(changed)
                points[method] = data
            saved.append(
                dict(id=did, source=i, alternatives=points, old=result(best.text)["method"])
            )
        print(setname, "cumulative valid", len(saved), flush=True)
        emit(out, saved)


def summarize(rows, development=True):
    sub = [r for r in rows if (r["source"] < 3) == development]
    for budget in (0.0, 0.25, 0.35, 0.5, 1000.0):
        chosen = []
        mode = Counter()
        real = Counter()
        for row in sub:
            options = row["alternatives"]
            k = (
                row["old"]
                if budget == 0
                else min(
                    options, key=lambda k: options[k]["price"] / (1 if k == "F" else 1 + budget)
                )
            )
            mode[k] += 1
            q = options[k]
            chosen.append(q)
            for x in ("word", "phrase"):
                if all(x in value for value in options.values()):
                    real[x + "_n"] += 1
                    real[x] += q[x]
        print(
            budget,
            dict(mode),
            round(sum(c["price"] for c in chosen), 1),
            sum(c["changes"] for c in chosen),
            sum(t["words"] for t in chosen),
            12 * len(chosen),
            dict(real),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--load", action="store_true")
    args = p.parse_args()
    if not args.load:
        evaluate(args.root, args.out)
    data = json.loads(args.out.read_text())
    for dev in (True, False):
        summarize(data, dev)
