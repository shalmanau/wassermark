"""Crossed ablation for an outer single-group code and gated events."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import median
from random import Random
from time import perf_counter

from research.communication194.geometry import records
from research.holdout198.attacks import local
from research.meaning_native.experiment import trials
from wassermark.meaning_boundary import columns
from wassermark.meaning_invariant import Invariant, links
from wassermark.meaning_spread import LinkProfile, candidates
from wassermark.meaning_text import SEED, _Profile, _pieces, apply, WORD_RE
from wassermark.meaning_reviewcost import ReviewCost


class Gated(LinkProfile):
    def __init__(self, p, b):
        super().__init__(p, b)
        self._eventkey = Invariant(p).key

    def _links(self, left, seq, right):
        return links(self._eventkey, left, seq, right) & self.mask


def profile(mode, p):
    if mode == "I":
        return Invariant(p)
    if mode == "F":
        return _Profile(p, False, SEED)
    cls = Gated if mode.startswith("S") else LinkProfile
    return cls(p, int(mode[-1]))


def read(text, mode, bits, guard=12):
    p = _pieces(text)
    pr = profile(mode, p)
    if mode in ("I", "F"):
        v = pr.value()
        if not v & ((1 << guard) - 1):
            return (v >> guard) & ((1 << bits) - 1)
        return
    results = {
        r.data & ((1 << bits) - 1)
        for r in candidates(tuple(pr.symbols()), int(mode[-1]), guard)
    }
    if len(results) == 1:
        return next(iter(results))


def write(p, style, text, bank, mode, msg, bits, guard=12):
    pr = profile(mode, p)
    r = 0 if mode in ("I", "F") else pr.layer.r
    width = r + bits + guard
    need = (pr.value() ^ (msg << (guard + r))) & ((1 << width) - 1)
    choices, variants = columns(pr, bank, width)
    picks = min(
        style.search(choices, variants, need, width), key=style.price, default=None
    )
    if picks:
        out = apply(text, picks)
        assert read(out, mode, bits, guard) == msg
        return out, picks


def corruptions(t, did):
    yield from local(t, did).items()
    source = list(WORD_RE.finditer(t))
    choices = [i for i, w in enumerate(source) if w[0].isalpha() and len(w[0]) >= 4]
    rng = Random(int(did) + 196003)
    for k in range(3):
        which = rng.sample(choices, 3)
        out = t
        for i in sorted(which, reverse=True):
            m = source[i]
            replacement = rng.choice(
                [source[j][0] for j in choices if source[j][0] != m[0]]
            )
            out = out[: m.start()] + replacement + out[m.end() :]
        yield f"three{k}", out


def run(source, cache, out):
    rows = {}
    for item, bank in records(source, cache):
        did = item["id"]
        msg = int(dict(trials(did))["raw0"], 16)
        t = item["text"]
        p = _pieces(t)
        style = ReviewCost(t)
        rows[did] = {}
        for bits in (16, 32):
            target = msg & ((1 << bits) - 1)
            for mode in ("F", "I", "P5", "P6", "S5", "S6"):
                label = f"{mode}-{bits}"
                row = {}
                start = perf_counter()
                result = write(p, style, t, bank, mode, target, bits)
                row["time"] = round(perf_counter() - start, 5)
                if result:
                    marked, selected = result
                    row.update(n=len(selected), risk=style.price(selected))
                    for key, text in corruptions(marked, did):
                        y = read(text, mode, bits)
                        row[key] = (
                            "ok"
                            if y == target
                            else ("wrong" if y is not None else "miss")
                        )
                rows[did][label] = row
    for label in next(iter(rows.values())):
        cells = [v[label] for v in rows.values() if "n" in v[label]]
        print(
            label,
            len(cells),
            *[sum(r[k] == "ok" for r in cells) for k in ("word", "drop", "group")],
            round(sum(r[f"three{i}"] == "ok" for r in cells for i in range(3)) / 3, 2),
            *(
                [round(median(r[k] for r in cells), 1) for k in ("n", "risk")]
                if cells
                else []
            ),
            flush=True,
        )
    out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("source", "cache", "out"):
        p.add_argument(a, type=Path)
    run(**vars(p.parse_args()))
