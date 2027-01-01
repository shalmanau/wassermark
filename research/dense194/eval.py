"""Paired candidate-bank comparison, retaining any editorial refusals."""

from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median, mean
import argparse
from time import perf_counter
import json
from collections import Counter

from wassermark.meaning_expand import _proposals
from wassermark.meaning_text import Edit, words
from wassermark.meaning_native import prepare, safe_bank, checked_write
from wassermark.meaning_protocol import recover
from wassermark.meaning_boundary import bound
from wassermark.meaning_native import _span_key
from wassermark.meaning_syntax import parse_session
from research.meaning_native.experiment import trials
from .baselines import emit, dataset


def joined(text, options):
    return safe_bank(text, prepare(text, options))


def card(doc, text, e):
    return dict(
        doc=doc,
        **asdict(e),
        old=text[e.start : e.end],
        window=text[max(0, e.start - 68) : e.start]
        + "["
        + text[e.start : e.end]
        + " → "
        + e.text
        + "]"
        + text[e.end : e.end + 65],
    )


def run(folder, inp, base, out, test=False, preliminary=False, pilot=None):
    if pilot == "rotations":
        from .rotations import edits as generate
    elif pilot == "branching":
        from .branching import edits as generate
    else:

        def generate(text, folder):
            return _proposals(text, folder, strict=not preliminary)

    out.mkdir(exist_ok=True, parents=True)
    records = []
    proposals = []
    counts = Counter()
    for doc, text in dataset(inp):
        cache = json.loads((base / (doc + ".json")).read_text())
        assert cache["sha"] == sha256(text.encode()).hexdigest()
        before = [Edit(**e) for v in cache["pools"].values() for e in v]
        old = joined(text, before)
        assert [asdict(e) for e in old] == cache["bank"]
        tic = perf_counter()
        with parse_session():
            added = generate(text, folder)
        elapsed = perf_counter() - tic
        after = joined(text, before + added)
        known = {_span_key(text, e) for e in old}
        more = [e for e in after if e.kind.startswith("expand-") and _span_key(text, e) not in known]
        counts.update(e.kind for e in more)
        proposals.extend(card(doc, text, e) for e in more)
        b0, b1 = bound(text, old), bound(text, after)
        record = dict(
            id=doc,
            hash=cache["sha"],
            words=len(words(text)),
            before=b0,
            after=b1,
            delta=b1 - b0,
            n=len(more),
            seconds=elapsed,
        )
        if test:
            result = {}
            for name, bank in (("old", old), ("new", after)):
                result[name] = []
                for key, m in trials(doc):
                    if key not in ("raw0", "raw1", "raw2"):
                        continue
                    packet = checked_write(text, m, bank)
                    ok = bool(
                        packet and packet.edits and getattr(recover(packet.text), "message", None) == m
                    )
                    result[name].append(
                        dict(
                            ok=ok,
                            type=key,
                            edits=len(packet.edits) if packet else 0,
                            new=sum(e.kind.startswith("expand-") for e in packet.edits) if packet else 0,
                        )
                    )
            record["results"] = result
        print(doc, len(more), round(b1 - b0, 2), round(elapsed, 2), flush=True)
        records.append(record)
    print(
        "summary",
        len(records),
        len(proposals),
        median(x["delta"] for x in records),
        mean(x["delta"] for x in records),
        counts,
    )
    emit(records, out / "metrics.json")
    emit(proposals, out / "cards.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("folder", "inp", "base", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--test", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--preliminary", action="store_true")
    group.add_argument("--pilot", choices=("rotations", "branching"))
    run(**vars(p.parse_args()))
