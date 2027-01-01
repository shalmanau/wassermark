"""Matched before/after validation on the new marked texts, with fixed messages."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from wassermark.meaning_channel import profile
from wassermark.meaning_text import _pieces

from ..joint import Joint
from ..samples import HERE as PARENT, documents
from ..stress import FAMILIES, ROOT, Reader, aggregate, failures, legal, targeted, typos
from .codec import CheckedWriter
from .replay import HERE, classify


class CheckedReader(Reader):
    def __init__(self, work):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "research.side202.checks.blind"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", cwd=work,
            env={
                "PYTHONPATH": f"{ROOT}/src:{ROOT}", "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "TMPDIR": str(work),
            },
        )


def audit(reader, row, bank, message, packet, marked, edits):
    original = profile("P", _pieces(marked)).value()
    out = {kind: Counter() for kind in FAMILIES}
    effects = {kind: Counter() for kind in FAMILIES}
    for trials in (
        [("clean", marked)],
        legal(row["text"], marked, edits, bank),
        typos(row["id"], marked),
        targeted(marked, packet),
    ):
        for kind, text in trials:
            before, after = reader.read(text)
            first, final = classify(before, message), classify(after, message)
            effects[kind][first + "_to_" + final] += 1
            if final == "ok":
                result = "ok"
            else:
                result = final + "_" + failures(text, packet, original)
            out[kind][result] += 1
    assert out["clean"] == {"ok": 1}
    return out, effects


def attempt(reader, row, bank, book, message):
    writer = CheckedWriter(row["text"], bank)
    history = []
    for packet in Joint(book).options(message)[:4]:
        choice = writer.send(packet, message)
        if not choice:
            history.append("selector")
            continue
        marked, edits = choice
        before, got = reader.read(marked)
        history.append(classify(got, message))
        if got == message:
            assert before == got
            stats, effects = audit(reader, row, bank, message, packet, marked, edits)
            return dict(
                attempts=history, width=packet.width, edits=len(edits),
                stats=stats, effects=effects,
            )
    return dict(attempts=history or ["unsupported"])


def summarize(old, data):
    matched = {}
    for budget, index in (("one", 0), ("four", -1)):
        matched[budget] = Counter(
            ("1" if doc["attempts"][index] == "ok" else "0")
            + ("1" if old[did]["joint"][index]["outcome"] == "ok" else "0")
            for did, doc in data.items()
        )
    changed = {}
    accepted = {did: doc for did, doc in data.items() if "stats" in doc}
    for kind in FAMILIES:
        tally = Counter()
        for doc in accepted.values():
            tally.update(doc["effects"][kind])
        changed[kind] = tally
    return dict(
        paired_C_first=matched,
        outcomes=Counter(doc["attempts"][-1] for doc in data.values()),
        all_attempts=Counter(x for doc in data.values() for x in doc["attempts"]),
        stats=aggregate({did: doc["stats"] for did, doc in accepted.items()}),
        effects=changed,
        unmarked_accepts=sum(d["unmarked"] for d in data.values()),
    )


def run(base, work):
    old = json.loads((PARENT / "pair_delivery.json").read_text())["documents"]
    results = {}
    reader = CheckedReader(work.resolve())
    try:
        for row, bank, book, samples in documents(base):
            outcome = attempt(reader, row, bank, book, samples["pair"][0])
            outcome["unmarked"] = bool(reader.read(row["text"])[1])
            results[row["id"]] = outcome
            if len(results) % 5 == 0:
                print(len(results), sum("stats" in d for d in results.values()))
    finally:
        reader.close()
    assert len(results) == 40
    summary = summarize(old, results)
    print(summary)
    (HERE / "result.json").write_text(json.dumps(
        dict(summary=summary, documents=results), indent=2
    ) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    run(args.base, args.work)
