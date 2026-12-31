"""Exploratory extension of S134's exact small-nullity fallback (SEARCH.md)."""

from pathlib import Path
import json
import sys

from wassermark.meaning_bag import Bag, Reading, TRAIL, read
from wassermark.meaning_frame import serialize
from wassermark.meaning_select import _edges, _conflicts, capacity
from wassermark.meaning_text import Encoded, apply
from wassermark.word_payload import BinaryBasis, _indices

from .channel import Hex, checked_write
from .measure import OLD_PROTECTED, trial
from .rank import HERE, inputs


def restrict(point, moves, flag, active):
    """Keep only combinations selecting (or omitting) the given edit."""
    pivot = next((v for v in moves if v & flag), None)
    if pivot is None:
        return (point, moves) if bool(point & flag) == active else None
    if bool(point & flag) != active:
        point ^= pivot
    free = tuple(v ^ pivot if v & flag else v for v in moves if v != pivot)
    return point, free


def compatible(choices, target, width, budget=2_000_000):
    """Enumerate compatible solutions using the standard selector's exact prices."""
    rows = _edges(choices, width)
    basis = BinaryBasis()
    moves = []
    for c in rows:
        rem, mask = basis.reduce(c.delta)
        if rem:
            basis.add(c.delta, c.index)
        else:
            moves.append(mask ^ c.flag)
    rem, point = basis.reduce(target)
    result = dict(free=len(moves), nodes=0, solutions=0, complete=True)
    if rem:
        return result, None
    if len(moves) > 30:
        result.update(complete=False, stopped="nullity")
        return result, None

    # Process each overlapping pair once, starting with common endpoints.
    conflicts = _conflicts(rows) if rows else []
    prices = {c.index: c.price for c in rows}
    processed = 0
    rules = []
    for i in sorted(prices, key=lambda j: -conflicts[j].bit_count()):
        later = conflicts[i] & ~processed
        if later:
            rules.append((1 << i, tuple(1 << j for j in _indices(later))))
        processed |= 1 << i
    best = None

    def visit(selection, free, k):
        nonlocal best
        if result["nodes"] >= budget:
            result.update(complete=False, stopped="budget")
            return
        result["nodes"] += 1
        if not free:
            cost = 0
            for i in _indices(selection):
                if conflicts[i] & selection:
                    return
                cost += prices[i]
            result["solutions"] += 1
            if best is None or (cost, selection) < best:
                best = cost, selection
            return
        if k == len(rules):
            visit(selection, free[1:], k)
            visit(selection ^ free[0], free[1:], k)
            return
        flag, others = rules[k]
        # All solutions either omit this edit, or choose it and omit its neighbors.
        omit = restrict(selection, free, flag, False)
        if omit is not None:
            visit(*omit, k + 1)
        if not result["complete"]:
            return
        take = restrict(selection, free, flag, True)
        for other in others:
            if take is None:
                break
            take = restrict(*take, other, False)
        if take is not None:
            visit(*take, k + 1)

    visit(point, tuple(moves), 0)
    if best is None:
        return result, None
    return result, tuple(sorted(_indices(best[1])))


class Retry:
    """Never replace a successful S134 choice or bypass a style check."""

    def __init__(self, length_or_radius):
        super().__init__(length_or_radius)
        self.attempts = []

    def write(self, source, edits, mail):
        report, packet = super().write(source, edits, mail)
        if packet is not None:
            return report, packet
        width, target, choices, variants = self.problem(source, edits, mail)
        if not target or capacity(choices) + 5 < width:
            return report, None
        diagnostics, indices = compatible(choices, target, width)
        self.attempts.append(diagnostics)
        if not indices:
            return report, None
        chosen = tuple(sorted((variants[i] for i in indices), key=lambda e: e.start))
        text = apply(source, chosen)
        if self.read(text) != Reading(mail, 0):
            raise ArithmeticError("additional selection did not round-trip")
        return report, Encoded(text, chosen, True, width)


class RetryH1(Retry, Hex):
    pass


class RetryE1(Retry, Bag):
    combined = staticmethod(read)

    def guarded_write(self, bank, mail):
        width = serialize(mail)[1] + TRAIL + self.check
        return checked_write(self, bank, mail, width)


def experiment(work, *, alternate=False):
    primary = json.loads((HERE / ("alternative.json" if alternate else "result.json")).read_bytes())
    length = primary["length"]
    banks = inputs(work)
    outputs = {}
    modes = [("H1", lambda: RetryH1(length))]
    if not alternate:
        modes.append(("E1", lambda: RetryE1(2)))
    for mode, build in modes:
        writer, reader = build(), build()
        rows = []
        for prior in primary["trials"]:
            name, msg, method = prior["id"], prior["message"], prior["old"]
            writer.attempts = []
            row = trial(name, banks[name], msg, writer, reader, {"method": method})
            row["search"] = writer.attempts
            row["written"] = row.pop("h1")
            if mode == "H1" and prior["h1"]:
                assert row["sha256"] == prior["sha256"] and not row["search"]
            if mode == "E1" and method == "E1":
                assert row["written"] and not row["search"]
            rows.append(row)
            if writer.attempts:
                print(mode, name, msg, row["written"], writer.attempts, flush=True)
        passed = [r for r in rows if r["written"] and r["all_exact"]]
        extra = [r for r in passed if r["old"] not in OLD_PROTECTED]
        summary = dict(written=sum(r["written"] for r in rows), passing_all=len(passed), added=len(extra),
                       protected=sum(r["old"] in OLD_PROTECTED for r in rows) + len(extra),
                       budget_stops=sum(not a["complete"] for r in rows for a in r["search"]))
        print(mode, summary, flush=True)
        outputs[mode] = dict(summary=summary, rows=rows)
    return outputs


if __name__ == "__main__":
    alternate = sys.argv[1:2] == ["--alternate"]
    data = experiment(Path(sys.argv[1 + int(alternate)]), alternate=alternate)
    output = "search_248.json" if alternate else "search.json"
    (HERE / output).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
