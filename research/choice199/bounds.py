"""Upper bounds on expression of a fixed packet by the existing edit bank."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from math import log2
from pathlib import Path
from statistics import median

from research.communication194.geometry import records, sizes
from research.meaning_native.experiment import trials
from wassermark.meaning_boundary import columns
from wassermark.meaning_channel import GUARD, GROUP_BITS, profile
from wassermark.meaning_message import pack
from wassermark.meaning_select import _edges, capacity
from wassermark.meaning_text import _pieces
from wassermark.word_payload import BinaryBasis

OLD = {"A": ("independent.jsonl", "indFinal"), "B": ("holdoutSecond.jsonl", "checkFinal")}
HERE = Path(__file__).parent
LAYOUTS = {"tag": 13, "fixed": 0}
MODES = "PIV"


def documents(base):
    for corpus, (source, cache) in OLD.items():
        seen = set()
        for item, bank in records(base / source, base / cache):
            did = item["id"]
            assert did not in seen
            seen.add(did)
            message = dict(trials(did))["raw0"]
            assert pack(message) == (int(message, 16) << 1, 33)
            yield corpus, did, item["text"], message, bank
        assert len(seen) == 40


@dataclass
class Trial:
    mode: str
    layout: str
    width: int
    target: int
    goal: int
    choices: list
    variants: list


def cases(text, message, bank):
    assert GROUP_BITS == 5 and GUARD == 12
    p = _pieces(text)
    for mode in MODES:
        pr = profile(mode, p)
        initial = pr.value()
        r = pr.layer.r if mode == "P" else 0
        for layout, extra in LAYOUTS.items():
            n = 32 + r + extra
            goal = int(message, 16) << (extra + r)
            target = (initial ^ goal) & ((1 << n) - 1)
            rows, edits = columns(pr, bank, n)
            yield p, Trial(mode, layout, n, target, goal, rows, edits)


def components(choices):
    """Intersecting intervals form one component, touching is compatible."""
    groups = []
    end = None
    for row in sorted(choices, key=lambda x: x.start):
        if end is None or row.start >= end:
            groups.append([])
            end = row.end
        end = max(row.end, end)
        groups[-1].append(row)
    return dict(enumerate(groups))


def measure(p, case):
    n = case.width
    rows = case.choices
    full = BinaryBasis()
    prefix = BinaryBasis()
    low = (1 << (n - 32)) - 1
    for i, c in enumerate(rows):
        full.add(c.delta, i)
        prefix.add(c.delta & low, i)
    ok = not full.reduce(case.target)[0]
    guard_ok = not prefix.reduce(case.target & low)[0]
    bits = full.rank - prefix.rank if guard_ok else None
    parts = components(rows)
    large = {}
    if case.mode != "P":
        large = {i: part for i, part in parts.items() if capacity(part) >= 16}
    paths = capacity(rows)
    small = {i: part for i, part in parts.items() if i not in large}
    visible = sum(map(log2, sizes(small, n)))
    for part in large.values():
        sub = BinaryBasis()
        for i, c in enumerate(part):
            sub.add(c.delta, i)
        visible += min(sub.rank, capacity(_edges(part, n)))
    tighter = visible
    if case.mode == "P":
        sentences = defaultdict(list)
        for row in rows:
            sentences[p.groups[row.start // 2]].append(row)
        counts = sizes(sentences, n)
        assert all(q <= 32 for q in counts)
        tighter = sum(map(log2, counts))
    assert tighter <= visible + 1e-8 and visible <= paths + 1e-8
    return dict(
        width=n,
        choices=len(rows),
        large=len(large),
        paths=round(paths, 4),
        local=round(visible, 4),
        grouped=round(tighter, 4),
        rank=full.rank,
        guard_rank=prefix.rank,
        upper=bits,
        allowed=ok,
    )


def aggregate(data):
    summary = {}
    for layout in LAYOUTS:
        for mode in MODES:
            cells = [doc[layout][mode] for doc in data.values()]
            row = {k: round(median(c[k] for c in cells), 2)
                   for k in ("width", "choices", "paths", "local", "grouped", "rank")}
            row.update(
                median_upper=median((c["upper"] or 0) for c in cells),
                large=sum(c["large"] for c in cells),
                all_linear=sum(c["upper"] == 32 for c in cells),
                blocked_prefix=sum(c["upper"] is None for c in cells),
                allowed=sum(c["allowed"] for c in cells),
            )
            summary[layout + "-" + mode] = row
        summary[layout + "-any"] = sum(
            any(d[layout][m]["allowed"] for m in MODES) for d in data.values()
        )
    return summary


def run(base):
    data = {k: {} for k in OLD}
    for corpus, did, text, message, bank in documents(base):
        doc = {k: {} for k in LAYOUTS}
        for p, case in cases(text, message, bank):
            doc[case.layout][case.mode] = measure(p, case)
        data[corpus][did] = doc
    summary = {k: aggregate(v) for k, v in data.items()}
    for k, tables in summary.items():
        for label, stats in tables.items():
            print(k, label, stats)
    out = dict(summary=summary, documents=data)
    (HERE / "bounds.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path, help="directory with the original S154 bank")
    run(parser.parse_args().base)
