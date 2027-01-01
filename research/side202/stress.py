"""Reconstruct the committed choices, send only article text to a fresh reader."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import re
import subprocess
import sys

from wassermark.meaning_channel import profile
from wassermark.meaning_text import _pieces, apply

from .channel import Writer
from .codec import Book
from .joint import Joint
from .samples import HERE, documents

ROOT = HERE.parents[1]
FAMILIES = ("clean", "undo", "add", "swap", "typo", "target")


class Reader:
    def __init__(self, work):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "research.side202.blind"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", cwd=work,
            env={
                "PYTHONPATH": f"{ROOT}/src:{ROOT}", "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "TMPDIR": str(work),
            },
        )

    def read(self, article):
        self.proc.stdin.write(json.dumps(article, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("blind receiver failed")


def legal(original, marked, edits, bank):
    known = {marked}
    for i in range(len(edits)):
        text = apply(original, edits[:i] + edits[i + 1:])
        if text not in known:
            known.add(text)
            yield "undo", text
    for changes, stage in ((0, "add"), (1, "swap")):
        for alt in bank:
            keep = tuple(c for c in edits if c.end <= alt.start or alt.end <= c.start)
            if len(edits) - len(keep) == changes:
                text = apply(original, (*keep, alt))
                if text not in known:
                    known.add(text)
                    yield stage, text


def typos(did, marked):
    sites = []
    for m in re.finditer(r"[^\W\d_]{4,}", marked):
        for i in range(m.start() + 1, m.end() - 2):
            if marked[i] != marked[i + 1]:
                sites.append(i)
                break
    rng = Random(f"S202:typos:{did}")
    for i in rng.sample(sites, min(64, len(sites))):
        yield "typo", marked[:i] + marked[i:i + 2][::-1] + marked[i + 2:]


def targeted(marked, packet):
    for _, word in packet.refs:
        for match in re.finditer(r"(?<!\w)" + re.escape(word) + r"(?!\w)", marked):
            i = match.start()
            alphabet = "0123456789" if marked[i].isdecimal() else "АБ"
            changed = alphabet[1] if marked[i] == alphabet[0] else alphabet[0]
            yield "target", marked[:i] + changed + marked[i + 1:]


def failures(text, packet, original):
    pr = profile("P", _pieces(text))
    correction = pr.layer.locate(pr.value())
    if not correction or correction[0] != original:
        return "wire"
    return "new_collision" if Book(text).retains(packet) else "missing_reference"


def audit(reader, doc, row, bank, book, message):
    history = doc["joint"]
    if history[-1]["outcome"] != "ok":
        return
    packet = Joint(book).options(message)[len(history) - 1]
    marked, edits = Writer(row["text"], bank).choose(packet)
    assert packet.width == history[-1]["bits"]
    assert len(edits) == history[-1]["edits"]
    original = profile("P", _pieces(marked)).value()
    out = {kind: Counter() for kind in FAMILIES}
    for trials in (
        [("clean", marked)],
        legal(row["text"], marked, edits, bank),
        typos(row["id"], marked),
        targeted(marked, packet),
    ):
        for kind, text in trials:
            got = reader.read(text)
            if got == message:
                result = "ok"
            else:
                reason = failures(text, packet, original)
                result = ("wrong_" if got else "lost_") + reason
                assert result != "wrong_new_collision"
            out[kind][result] += 1
    assert out["clean"] == {"ok": 1}
    return out


def aggregate(data):
    summary = {}
    groups = {k: (k,) for k in FAMILIES}
    groups["all_bank"] = ("undo", "add", "swap")
    for category, kinds in groups.items():
        counts = Counter()
        complete = touched = 0
        for doc in data.values():
            trials = Counter()
            for k in kinds:
                trials.update(doc[k])
            if trials:
                touched += 1
                complete += set(trials) == {"ok"}
                counts.update(trials)
        summary[category] = dict(
            documents=touched, all_ok=complete, total=sum(counts.values()), counts=counts
        )
    return summary


def run(base, work):
    old = json.loads((HERE / "pair_delivery.json").read_text())["documents"]
    data = {}
    reader = Reader(work.resolve())
    try:
        for row, bank, book, samples in documents(base):
            did = row["id"]
            outcome = audit(reader, old[did], row, bank, book, samples["pair"][0])
            if outcome:
                data[did] = outcome
                print(len(data), sum(sum(r.values()) for r in outcome.values()))
    finally:
        reader.close()
    assert len(data) == 14
    summary = aggregate(data)
    print(summary)
    out = dict(summary=summary, documents=data)
    (HERE / "stress.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("work", type=Path, help="empty temporary directory for the reader")
    args = parser.parse_args()
    run(args.base, args.work)
