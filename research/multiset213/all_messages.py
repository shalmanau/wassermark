"""Exact coverage on all 1000-word articles. Never used to choose messages."""

from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from research.holdout198.cache import documents, fetch
from research.holdout198.study import EVAL_HASH, messages
from wassermark.meaning_native import prepare, safe_bank
from wassermark.meaning_select import _residual

from .codec import P10, S205
from .exact import count, quotient
from .study import SPLITS


@lru_cache(maxsize=3)
def masks(d):
    # Low halves of all adjacent block pairs, in little endian bit order.
    size = 1 << max(0, d - 3)
    result = []
    for k in range(d):
        if k < 3:
            pair = bytes(((0x55, 0x33, 0x0F)[k],))
        else:
            width = 1 << (k - 3)
            pair = bytes([255]) * width + bytes(width)
        result.append(int.from_bytes(pair * (size // len(pair)), "little"))
    return result


def translate(support, shift, halves):
    """Permute indices i -> i XOR shift in a packed indicator vector."""
    while shift:
        block = shift & -shift
        low = halves[block.bit_length() - 1]
        support = ((support & low) << block) | ((support >> block) & low)
        shift ^= block
    return support


def exhaustive(origin, groups, message, width=33):
    pivots, rows = quotient(groups)
    positions = [i for i in range(width) if i not in pivots]
    d = len(positions)
    if d > 23:
        result = count(origin, groups, message)
        return result["messages"], result["reachable"], "join"

    def compress(x):
        return sum(((x >> i) & 1) << j for j, i in enumerate(positions))

    start = compress(_residual(pivots, origin)[0])
    payload = compress(_residual(pivots, message)[0])
    h = sum(k < 16 for k in positions)
    support = 1
    halves = masks(d)
    for row in sorted(rows, key=len, reverse=True):
        before = support
        for step in row[1:]:
            support |= translate(before, compress(step), halves)
        if support.bit_count() == 1 << d:
            break
    offset = (start >> h) << h
    classes = (support >> offset) & ((1 << (1 << h)) - 1)
    size = classes.bit_count() << (16 - h)
    found = bool((support >> (start ^ payload)) & 1)
    return size, found, "bits"


def measure(profile, text, bank, message):
    state = profile.geometry(text, bank)
    if state is None:
        return dict(messages=0, reachable=False, method="empty")
    origin, buckets = state
    control = profile.width(1) - 16

    def project(x):
        value = profile.project(x, 1)
        return ((value & ((1 << control) - 1)) << 16) | ((value >> control) & 0xFFFF)

    size, found, method = exhaustive(
        project(origin),
        [[project(op.step) for op in row] for row in buckets],
        message,
        profile.width(1),
    )
    return dict(messages=size, reachable=found, method=method)


def summarize(rows):
    assert len(rows) == 80
    result = {}
    for p in (S205, P10):
        cells = [r[p.name] for r in rows]
        result[p.name] = dict(
            fraction=sum(v["messages"] for v in cells) / (len(rows) * 65536),
            empty=sum(v["messages"] == 0 for v in cells),
            full=sum(v["messages"] == 65536 for v in cells),
            feasible=sum(v["reachable"] for v in cells),
            missed=[r["index"] for r in rows if r[p.name]["missed"]],
        )
    diffs = [r["P10"]["messages"] - r["S205"]["messages"] for r in rows]
    result.update(
        larger=sum(x > 0 for x in diffs),
        smaller=sum(x < 0 for x in diffs),
        equal=sum(x == 0 for x in diffs),
        delta=sum(diffs) / (len(rows) * 65536),
    )
    return result


def run(root, output):
    source = root / "test.jsonl"
    assert sha256(source.read_bytes()).hexdigest() == EVAL_HASH
    results = {}
    for split, (start, stop) in SPLITS.items():
        ref = {
            r["index"]: r
            for r in map(json.loads, (output / (split + ".jsonl")).read_text().splitlines())
            if r["n"] == 1000
        }
        rows = []
        for i, did, _, text in documents(source, start, stop, [1000]):
            raw, _ = fetch(root / "cache" / "1000" / (did + ".json"), text)
            bank = safe_bank(text, prepare(text, raw))
            msg = int(messages(i, did, [None] * 160)["raw0"][-4:], 16)
            row = dict(index=i)
            for p in (S205, P10):
                cell = row[p.name] = measure(p, text, bank, msg)
                previous = ref[i][p.name]
                assert not previous["outside"] or not cell["reachable"]
                assert previous["clean"] != "ok" or cell["reachable"]
                cell["missed"] = cell["reachable"] and previous["clean"] != "ok"
            rows.append(row)
            print(split, i, flush=True)
        results[split] = dict(summary=summarize(rows), articles=rows)
        print(results[split]["summary"], flush=True)
    (output / "all-messages.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
