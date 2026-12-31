"""One independent word or phrase edit at a time, plus mechanical controls."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from wassermark.meaning_text import WORD_RE, words

from .experiment import Receiver, trials
from .panels import emit, lines


def one(text, change, single):
    a, b = change
    if not (a and b and a != b and text.count(a) == 1):
        raise ValueError(f"Original span must occur once: {change!r}")
    aa, bb = words(a), words(b)
    if not aa or not bb or aa == bb:
        raise ValueError("A word must change")
    if single:
        if len(aa) != 1 or len(bb) != 1:
            raise ValueError("Expected a single word")
    elif max(len(aa), len(bb)) < 2:
        raise ValueError("Expected a phrase")
    start = text.index(a)
    if (start and text[start - 1].isalnum() and a[0].isalnum()) or (
        start + len(a) < len(text) and text[start + len(a)].isalnum() and a[-1].isalnum()
    ):
        raise ValueError("Change inside a word")
    return text.replace(a, b, 1)


def stress(text, did):
    seq = [m for m in WORD_RE.finditer(text) if m[0].isalpha() and len(m[0]) > 3]
    rng = random.Random(171000 + int(did))
    for m in rng.sample(seq, 12):
        diff = [q[0] for q in seq if words(q[0]) != words(m[0])]
        other = rng.choice(diff)
        yield text[: m.start()] + other + text[m.end() :]


def run(local, output, panels=None, letters=False):
    workload = trials
    if letters:
        from research.meaning_letters.run import letters as workload
    rows = lines(local / "metrics.jsonl")
    ids = [r["id"] for r in rows if r["trials"]["raw0"]["ok"]]
    if panels:
        assignment = json.loads((panels / "assignment.json").read_text())["edits"]
        proposals = json.loads((panels / "change" / "review.json").read_text())
        changes = {assignment[r["case"]]: r for r in proposals}
        assert set(changes) == set(ids) and len(ids) == len(proposals)
    receiver = Receiver()
    totals = Counter()
    records = {}
    try:
        for i in ids:
            text = (local / (i + ".raw0.txt")).read_text()
            msg = dict(workload(i))["raw0"]
            assert receiver.verify(text, msg)["copy"]["exact"], "Message schedule mismatch"
            results = {}
            if panels:
                cases = [
                    (kind, one(text, changes[i][kind], kind == "word"))
                    for kind in ("word", "phrase")
                ]
            else:
                cases = [("random", s) for s in stress(text, i)]
            for kind, modified in cases:
                res = receiver.verify(modified, msg)["copy"]
                tag = "exact" if res["exact"] else "wrong" if res["wrong"] else "missing"
                totals[(kind, tag)] += 1
                results.setdefault(kind, []).append(tag)
            records[i] = results
    finally:
        receiver.close()
    info = dict(
        documents=len(rows),
        sent=len(ids),
        counts={".".join(k): v for k, v in sorted(totals.items())},
    )
    print(info)
    emit(output, dict(**info, records=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("local", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--panels", type=Path)
    p.add_argument("--letters", action="store_true", help="S183 four-letter schedule")
    run(**vars(p.parse_args()))
