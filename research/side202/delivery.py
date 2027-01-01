"""Paired end-to-end test on every article of the original development set A."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from wassermark.meaning_channel import profile
from wassermark.meaning_text import _pieces, apply

from .channel import METHODS, Writer, read, source
from .samples import HERE, documents, extra_edits

GROUPS = ("title", "word", "pair")


def trial(row, writer, book, message, method, *, packet=None):
    if packet is None:
        packet = source(book, message, method)
    if not packet:
        return dict(outcome="unsupported")
    data = dict(bits=packet.width, pointer=bool(packet.refs))
    attempt = writer.choose(packet)
    if attempt is None:
        return dict(data, outcome="selector")
    marked, edits = attempt
    data.update(edits=len(edits))
    received = read(marked, method)
    if received != message:
        return dict(data, outcome="substitution" if received else "mismatch")
    data["outcome"] = "ok"
    extra = extra_edits(row["id"], writer.bank, fixed=edits, n=1)
    if not extra:
        return dict(data, changed="unavailable")
    changed = apply(row["text"], [*edits, *extra])
    a, b = [profile("P", _pieces(t)) for t in (marked, changed)]
    if a.p.n != b.p.n:
        return dict(data, changed="segmentation")
    different = sum(x != y for x, y in zip(a.symbols(), b.symbols(), strict=True))
    assert different <= 1
    data["different"] = different
    r = b.layer.locate(b.value())
    assert r and r[0] == a.value()
    verified = read(changed, method)
    data["changed"] = (
        "ok" if verified == message else ("substitution" if verified else "lost")
    )
    return data


def aggregate(data):
    summary = {}
    for kind in GROUPS:
        summary[kind] = {}
        for method in METHODS:
            cells = [doc[kind][method] for doc in data.values()]
            success = [c for c in cells if c["outcome"] == "ok"]
            assert len(cells) == 40
            row = dict(
                counts=dict(Counter(c["outcome"] for c in cells)),
                changes=dict(Counter(c["changed"] for c in success)),
                direct=sum(c["pointer"] for c in success),
                changed_symbol=sum(c.get("different", 0) for c in success),
                median_edits=median(c["edits"] for c in success) if success else None,
            )
            if method != "hybrid":
                row["paired_hybrid"] = dict(Counter(
                    ("1" if doc[kind]["hybrid"]["outcome"] == "ok" else "0")
                    + ("1" if doc[kind][method]["outcome"] == "ok" else "0")
                    for doc in data.values()
                ))
            summary[kind][method] = row
            print(kind, method, row)
    return summary


def run(base):
    data = {}
    for row, bank, book, samples in documents(base):
        writer = Writer(row["text"], bank)
        doc = {}
        for kind in GROUPS:
            doc[kind] = {}
            for method in METHODS:
                if not samples[kind]:
                    result = dict(outcome="no_sample")
                else:
                    result = trial(row, writer, book, samples[kind][0], method)
                doc[kind][method] = result
        data[row["id"]] = doc
        if len(data) % 10 == 0:
            print(len(data))
    out = dict(summary=aggregate(data), documents=data)
    (HERE / "delivery.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)
