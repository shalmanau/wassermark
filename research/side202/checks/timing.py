"""One-CPU elapsed process time. Precomputed proposal bank, warm imports."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import process_time_ns

from ..codec import Book
from ..joint import Joint
from ..samples import documents
from .codec import CheckedWriter, read
from .replay import HERE


def duration(values):
    rows = sorted(values)
    return dict(
        n=len(rows), median_ms=round(median(rows), 3),
        p95_ms=round(rows[ceil(len(rows) * 0.95) - 1], 3),
    )


def send(text, message, bank):
    writer = CheckedWriter(text, bank)
    for packet in Joint(Book(text)).options(message)[:4]:
        choice = writer.send(packet, message)
        if choice and read(choice[0]) == message:
            return choice[0]


def run(base):
    records = list(documents(base))
    old = json.loads((HERE / "result.json").read_text())["documents"]
    # Warm model import, grammar and lookup caches independently.
    row, bank, _, samples = records[0]
    send(row["text"], samples["pair"][0], bank)
    accepted, sent, times, reads = [], [], [], []
    for row, bank, _, samples in records:
        msg = samples["pair"][0]
        start = process_time_ns()
        marked = send(row["text"], msg, bank)
        times.append((process_time_ns() - start) / 1e6)
        assert bool(marked) == ("stats" in old[row["id"]])
        if marked:
            accepted.append((marked, msg))
            sent.append(times[-1])
    for _ in range(5):
        for text, msg in accepted:
            start = process_time_ns()
            got = read(text)
            reads.append((process_time_ns() - start) / 1e6)
            assert got == msg
    out = dict(
        writes=duration(times), successful_writes=duration(sent), reads=duration(reads)
    )
    print(out)
    (HERE / "timing.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)
