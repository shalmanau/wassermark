"""Exploratory T trials on the first 80 articles only. See THIRD.md."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from research.confirm211.study import mix, status, tests as burst_examples
from research.holdout198.attacks import local, position
from research.holdout198.cache import documents, fetch
from research.holdout198.study import messages, EVAL_HASH
from wassermark.meaning_ladder import Unordered
from wassermark.meaning_native import prepare, safe_bank
from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_sparse import Found
from wassermark.meaning_text import Encoded, apply, _pieces
from wassermark.meaning_unordered import encode

from .study import middle
from .triple import CONTROL, SUFFIX, T, read_value

EVENTS = ("clean", "word", "drop", "group", "undo", "mix", "burst2", "split2", "merge2")


def total(text):
    p = _pieces(text)
    if p.n:
        return T.fold(Unordered(p).symbols())


def read16(text):
    v = total(text)
    if v is not None:
        result = read_value(v)
        if result is not None:
            return Found(format(result.data, "04x"), "U", bool(result.changed))


def strong(text, message, geometry):
    """The 16 data bits sit between 23 lower and two upper controls."""
    if geometry is None:
        return
    origin, buckets = geometry
    residual = origin ^ (int(message, 16) << T.checks)
    # The unmodified S205 full projector is the identity on 24+17 bits.
    candidate = encode(text, (residual, buckets), 17, 0, 2, 17, True)
    if candidate:
        marked, edits = candidate
        result = read16(marked)
        if result and result.message == message and not result.corrected:
            if not total(marked) & (CONTROL | SUFFIX):
                return Encoded(marked, tuple(edits), True, 41)


def merge2(text, did):
    p, _, which = position(text, did)
    if p.n < 2:
        return
    j = which[-1] + 1
    if j == len(p.tokens):
        j = which[0]
    new = text[:p.ends[j - 1]] + " " + text[p.starts[j]:]
    changed = _pieces(new)
    assert changed.tokens == p.tokens and changed.n == p.n - 1
    return new


def evaluate(packet, text, message, did):
    if packet is None:
        return {"clean": "refused"}
    assert apply(text, packet.edits) == packet.text
    result = read16(packet.text)
    assert status(result, message) == "ok" and not result.corrected
    level = {32: 1, 39: 2, 41: 3}[packet.width]
    ready = not total(packet.text) & (CONTROL | SUFFIX)
    assert ready or level < 3
    out = dict(
        clean="ok", depth=level, ready=ready,
        edits=len(packet.edits), cost=ReviewCost(text).price(packet.edits),
    )
    changed = local(packet.text, did)
    edits = list(packet.edits)
    del edits[Random(198781 + int(did)).randrange(len(edits))]
    changed["undo"] = apply(text, edits)
    changed["mix"] = mix(packet.text, did)
    for name, value in burst_examples(packet.text, did):
        if name == "burst3":
            break
        changed[name] = value
    merged = merge2(packet.text, did)
    if merged:
        changed["merge2"] = merged
    for name, value in changed.items():
        out[name] = status(read16(value), message)
        if ready or name in ("mix", "group") or (level == 2 and not name.endswith("2")):
            assert out[name] == "ok", (did, level, name)
    return out


def summary(rows):
    assert [r["index"] for r in rows] == list(range(80))
    both = [r for r in rows if r["lower"]["clean"] == r["third"]["clean"] == "ok"]
    report = dict(
        n=len(rows),
        both=len(both),
        paired_cost=middle(r["third"]["cost"] - r["lower"]["cost"] for r in both),
        raw_accept=sum(r["raw_accept"] for r in rows),
    )
    for name in ("lower", "third"):
        sent = [r[name] for r in rows if r[name]["clean"] == "ok"]
        report[name] = dict(
            depth=dict(Counter(str(v["depth"]) for v in sent)),
            ready=sum(v["ready"] for v in sent),
            cost=middle(v["cost"] for v in sent),
            edits=middle(v["edits"] for v in sent),
            outcomes={
                ev: dict(Counter(r[name][ev] for r in rows if ev in r[name]))
                for ev in EVENTS
            },
        )
    return report


def run(root, output):
    source = root / "test.jsonl"
    assert sha256(source.read_bytes()).hexdigest() == EVAL_HASH
    rows = []
    output.mkdir(exist_ok=True, parents=True)
    with (output / "third-dev.jsonl").open("w") as log:
        for i, did, _, text in documents(source, 0, 80, [1000]):
            raw, _ = fetch(root / "cache" / "1000" / (did + ".json"), text)
            bank = safe_bank(text, prepare(text, raw))
            msg = messages(i, did, [None] * 160)["raw0"][-4:]
            geometry = T.geometry(text, bank)
            lower = T.send16(text, msg, bank, geometry=geometry)
            third = strong(text, msg, geometry)
            row = dict(
                index=i, raw_accept=read16(text) is not None,
                lower=evaluate(lower, text, msg, did),
                third=evaluate(third, text, msg, did),
            )
            rows.append(row)
            print(json.dumps(row, separators=(",", ":")), file=log, flush=True)
            print(i, flush=True)
    report = json.dumps(summary(rows), indent=2)
    (output / "third-dev.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
