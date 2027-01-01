"""Nested volumes on the same prefix of articles, locked in LEVELS.md."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
from random import Random

from .evaluate import READERS, verdict, write_csv
from .protocol import CHANNELS, LIMITS, WRITERS, change, digest, packets
from .review import assemble, load_outputs, replacements

LEVELS = ("1", "2", "3", "5", "10", "all")


def groups(row, spans):
    """Sample by index, render in original order without retokenizing the output."""
    first = row.spans("local")[0][0]
    rest = [s.number for s in spans if s.number != first]
    Random(1982300 + int(row.did)).shuffle(rest)
    order = [first, *rest]
    assert len(order) == len(spans) and len(spans) >= 10
    for level in LEVELS:
        count = len(spans) if level == "all" else int(level)
        chosen = set(order[:count])
        yield level, [s for s in spans if s.number in chosen]


def outcomes(study, work, dest):
    outputs = load_outputs(work)
    with (dest / "trials.csv").open() as stream:
        trials = {(int(r["index"]), r["writer"], r["channel"], r["scope"]): r
                  for r in csv.DictReader(stream)}
    for row in packets(study):
        if row.index >= LIMITS["full"]:
            continue
        for channel in CHANNELS:
            ids = dict(index=row.index, writer=row.writer, channel=channel)
            if row.clean != "ok":
                for level in LEVELS:
                    yield dict(ids, level=level, status="unsent")
                continue
            spans = list(replacements(row, "full", channel, outputs))
            for level, selected in groups(row, spans):
                t = assemble(row.text, selected)
                signal, mode = verdict(READERS[row.writer](t), row.payload())
                if level in ("1", "all"):
                    scope = "local" if level == "1" else "full"
                    r = trials[row.index, row.writer, channel, scope]
                    assert (r["output_sha"], r[row.writer]) == (digest(t), signal)
                yield dict(
                    ids, level=level, status=signal, read_mode=mode,
                    n=len(selected), words=sum(change(s.before, s.after) == "words"
                                               for s in selected),
                    sha=digest(t),
                )


def summarize(rows):
    for channel in CHANNELS:
        for writer in WRITERS:
            previous = set()
            for level in LEVELS:
                sub = [r for r in rows if (r["channel"], r["writer"], r["level"])
                       == (channel, writer, level)]
                assert len(sub) == LIMITS["full"] == len({r["index"] for r in sub})
                ok = {r["index"] for r in sub if r["status"] == "ok"}
                changed = sum(int(r["words"]) for r in sub if r["status"] != "unsent")
                counts = Counter(r["status"] for r in sub)
                print(channel, writer, level, dict(counts), "changed", changed,
                      "regained", sorted(ok - previous) if level != "1" else [])
                previous = ok


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--generate", nargs=2, type=Path, metavar=("STUDY", "WORK"))
    args = p.parse_args()
    file = args.dest / "levels.csv"
    if args.generate:
        write_csv(file, list(outcomes(*args.generate, args.dest)))
    with file.open() as stream:
        summarize(list(csv.DictReader(stream)))
