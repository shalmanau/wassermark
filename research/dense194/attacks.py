"""Measure four-byte blind reading, including refused writes and single edits."""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

from wassermark.meaning_expand import _proposals
from wassermark.meaning_text import Edit, apply
from wassermark.meaning_native import checked_write
from wassermark.meaning_protocol import recover
from wassermark.meaning_syntax import parse_session
from research.meaning_native.experiment import trials
from .baselines import dataset
from .eval import joined


def status(text, message):
    r = recover(text)
    if getattr(r, "message", None) == message:
        return "ok"
    return "none" if getattr(r, "message", None) is None else "wrong"


def single(source, e):
    return source[e.start : e.end].isalpha() and e.text.isalpha()


def examine(source, doc, banks, index, message):
    tic = perf_counter()
    packets = {name: checked_write(source, message, bank) for name, bank in banks.items()}
    solve = perf_counter() - tic
    used = [e for p in packets.values() if p for e in p.edits]
    candidates = [
        e
        for e in banks["old"]
        if single(source, e) and all(f.end <= e.start or f.start >= e.end for f in used)
    ]
    seed = 19400000 + 10 * int(doc) + index
    challenge = random.Random(seed).choice(candidates) if candidates else None
    data = {}
    for name, p in packets.items():
        record = {"clean": "refused", "common": "refused" if challenge else "na", "undo": "na"}
        if p and p.edits:
            assert p.text == apply(source, p.edits)
            record.update(
                clean=status(p.text, message),
                edits=len(p.edits),
                expanded=sum(e.kind.startswith("expand-") for e in p.edits),
            )
            if challenge:
                target = apply(source, [*p.edits, challenge])
                record["common"] = status(target, message)
            own = [e for e in p.edits if single(source, e)]
            if own:
                pick = random.Random(seed + 1).choice(own)
                record["undo"] = status(apply(source, [e for e in p.edits if e != pick]), message)
        data[name] = record
    return dict(id=doc, trial=index, solve_s=round(solve, 3), common_n=len(candidates), **data)


def run(folder, inp, base, out, repeats=3, preliminary=False):
    previous = set()
    if out.exists():
        previous = {(r["id"], r["trial"]) for r in map(json.loads, out.read_text().splitlines())}
    with out.open("a") as stream:
        for doc, source in dataset(inp):
            if all((doc, i) in previous for i in range(repeats)):
                continue
            cache = json.loads((base / (doc + ".json")).read_text())
            original = [Edit(**e) for v in cache["pools"].values() for e in v]
            with parse_session():
                bank1 = joined(source, original)
                bank2 = joined(source, original + _proposals(source, folder, strict=not preliminary))
            assert [asdict(e) for e in bank1] == cache["bank"]
            for i, (tag, message) in enumerate(trials(doc)):
                if i >= repeats:
                    break
                assert tag == "raw" + str(i)
                if (doc, i) in previous:
                    continue
                entry = examine(source, doc, {"old": bank1, "new": bank2}, i, message)
                print(json.dumps(entry), file=stream, flush=True)
                print(doc, i, entry["old"]["clean"], entry["new"]["clean"], entry["solve_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("folder", "inp", "base", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--preliminary", action="store_true")
    run(**vars(p.parse_args()))
