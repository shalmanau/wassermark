"""Diagnostic exact grouped coverage for the seven cases named in EXACT.md."""

from __future__ import annotations

import argparse
from array import array
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from research.holdout198.cache import documents, fetch
from research.holdout198.study import EVAL_HASH, messages
from wassermark.meaning_native import prepare, safe_bank
from wassermark.meaning_select import _residual
from wassermark.meaning_unordered import _options
from wassermark.word_payload import BinaryBasis

from .codec import P10, S205
from .study import SPLITS


def quotient(groups):
    """Eliminate freely selectable binary rows, including newly binary ones."""
    basis = BinaryBasis()
    while True:
        dim = basis.rank
        remaining = []
        for row in groups:
            values = sorted({_residual(basis.pivots, x)[0] for x in row})
            assert values[0] == 0
            if len(values) == 2:
                basis.add(values[1], basis.rank)
            elif len(values) > 2:
                remaining.append(values)
        groups = remaining
        if basis.rank == dim:
            return basis.pivots, groups


def split(rows):
    a, b = [], []
    na = nb = 1
    for row in sorted(rows, key=lambda row: -len(row)):
        if na > nb:
            a, b = b, a
            na, nb = nb, na
        a.append(row)
        na *= len(row)
    if na > nb:
        return b, a, nb, na
    return a, b, na, nb


def count(origin, groups, message):
    """Values have their 16-bit payload at the low end and controls above."""
    pivots, rows = quotient(groups)
    data_rank = sum(bit < 16 for bit in pivots)
    start = _residual(pivots, origin)[0]
    a, b, na, nb = split(rows)
    table = defaultdict(lambda: array("H"))
    for v, _ in _options(a):
        table[v >> 16].append(v & 0xFFFF)
    classes = set()
    for v, _ in _options(b):
        target = start ^ v
        low = target & 0xFFFF
        for other in table.get(target >> 16, ()):
            classes.add(low ^ other)
        if len(classes) << data_rank == 65536:
            break
    return dict(
        left=na,
        right=nb,
        binary_rank=len(pivots),
        data_rank=data_rank,
        messages=len(classes) << data_rank,
        reachable=_residual(pivots, message)[0] in classes,
    )


def measure(profile, text, bank, message):
    origin, buckets = profile.geometry(text, bank)
    k = profile.width(1) - 16

    def project(v):
        value = profile.project(v, 1)
        return ((value & ((1 << k) - 1)) << 16) | ((value >> k) & 0xFFFF)

    return count(
        project(origin),
        [[project(op.step) for op in row] for row in buckets],
        message,
    )


def cases(output):
    for name in SPLITS:
        path = output / (name + ".jsonl")
        for r in map(json.loads, path.read_text().splitlines()):
            if r["n"] == 1000 and (
                r["S205"]["blocked"] or r["S205"]["clean"] != r["P10"]["clean"]
            ):
                yield r


def run(root, output):
    source = root / "test.jsonl"
    assert sha256(source.read_bytes()).hexdigest() == EVAL_HASH
    results = []
    for row in cases(output):
        i = row["index"]
        _, did, _, text = next(documents(source, i, i + 1, [1000]))
        raw, _ = fetch(root / "cache" / "1000" / (did + ".json"), text)
        bank = safe_bank(text, prepare(text, raw))
        msg = int(messages(i, did, [None] * 160)["raw0"][-4:], 16)
        cell = dict(index=i)
        for profile in (S205, P10):
            old = row[profile.name]
            item = measure(profile, text, bank, msg)
            assert not old["blocked"] or not item["messages"]
            assert not old["outside"] or not item["reachable"]
            assert old["clean"] != "ok" or item["reachable"]
            cell[profile.name] = item
        results.append(cell)
        print(cell, flush=True)
    (output / "exact.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
