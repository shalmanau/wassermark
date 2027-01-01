"""Re-read raw0 without any hints. Output hashes and aggregate measurements only."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from itertools import groupby
import json
from pathlib import Path
import re

from wassermark.meaning_channel import recover
from wassermark.meaning_protocol import Conflict, Found, recover as legacy
from wassermark.meaning_text import _pieces, words

from .protocol import CHANNELS, LIMITS, change, digest, packets
from .review import assemble, load_outputs, replacements, sample

HERE = Path(__file__).parent
READERS = {"new": recover, "old": legacy}
NUMBERS = re.compile(r"\d+")


def verdict(result, expected):
    if isinstance(result, Found):
        status = "ok" if result.message == expected else "wrong"
        return ("weak_" if result.tentative else "") + status, result.method
    if isinstance(result, Conflict):
        return "ambiguous", ""
    assert result is None
    return "none", ""


def read_both(text, expected):
    values = {}
    for reader, fn in READERS.items():
        result = fn(text)
        values[reader], values[reader + "_mode"] = verdict(result, expected)
        values[reader + "_corrected"] = int(result.corrected) if isinstance(result, Found) else ""
    return values


def group_class(a, b):
    """Count differing groups only when a direct ordinal comparison is possible."""
    def grouped(p):
        return [tuple(t for _, t in g)
                for _, g in groupby(zip(p.groups, p.tokens, strict=True), lambda p: p[0])]

    x, y = _pieces(a), _pieces(b)
    if x.n != y.n:
        return "resized"
    n = sum(i != j for i, j in zip(grouped(x), grouped(y), strict=True))
    return ("equal", "one", "many")[min(2, n)]


def distance(x, y):
    """Token edit distance, unit costs."""
    if x == y:
        return 0
    prev = list(range(len(y) + 1))
    for i, u in enumerate(x, 1):
        this = [i]
        for j, v in enumerate(y, 1):
            this.append(min(this[-1]+1, prev[j]+1, prev[j-1]+(u != v)))
        prev = this
    return prev[-1]


def measure(packet, scope, channel, outputs):
    spans = list(replacements(packet, scope, channel, outputs))
    altered = assemble(packet.text, spans)
    counts = Counter(change(s.before, s.after) for s in spans)
    stats = dict(
        change=change(packet.text, altered),
        groups=group_class(packet.text, altered),
        segments=len(spans),
        surface=counts["surface"],
        words=counts["words"],
        before=sum(len(words(s.before)) for s in spans),
        after=sum(len(words(s.after)) for s in spans),
        edits=sum(distance(words(s.before), words(s.after)) for s in spans),
        numbers=sum(NUMBERS.findall(s.before) != NUMBERS.findall(s.after) for s in spans),
        input_sha=digest(spans[0].before) if scope == "local" else digest(packet.text),
        output_sha=digest(altered),
    )
    return stats | read_both(altered, packet.payload())


def evaluate(rows, outputs, scopes):
    clean, trials = [], []
    for packet in rows:
        meta = dict(index=packet.index, writer=packet.writer, clean=packet.clean, mode=packet.mode)
        src = dict(meta)
        if packet.text:
            src["sha"] = digest(packet.text)
            src.update(read_both(packet.text, packet.payload()))
            signal = src[packet.writer]
            strong = signal in ("ok", "wrong")
            assert (signal if strong else "miss") == packet.clean
            assert (src[packet.writer+"_mode"] if strong else "") == packet.mode
        else:
            assert packet.clean == "refused"
        clean.append(src)
        for scope in scopes:
            if packet.index >= LIMITS[scope]:
                continue
            for channel in CHANNELS:
                trial = dict(meta, scope=scope, channel=channel)
                if packet.clean == "ok":
                    trial.update(measure(packet, scope, channel, outputs))
                trials.append(trial)
    return clean, trials


def review_rows(rows, outputs, labels, scopes):
    with labels.open() as stream:
        labels = list(csv.DictReader(stream, delimiter="\t"))
    notes = {r["key"]: r for r in labels}
    assert len(notes) == len(labels)
    result = []
    for scope in scopes:
        for _, writer, channel, i, span in sample(rows, outputs, scope):
            note = notes[span.key]
            assert note["meaning"] in ("ok", "uncertain", "drift")
            assert note["language_issue"] in ("0", "1")
            result.append(dict(
                scope=scope, writer=writer, channel=channel, index=i, segment=span.number,
                key=span.key, meaning=note["meaning"], language_issue=int(note["language_issue"]),
            ))
    if list(scopes) == list(LIMITS):
        assert {r["key"] for r in result} == notes.keys()
    return result


def write_csv(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(study, work, dest, scopes):
    from .report import summarize

    rows = list(packets(study))
    outputs = load_outputs(work)
    selected = review_rows(rows, outputs, HERE/"review.tsv", scopes)
    clean, trials = evaluate(rows, outputs, scopes)
    summary = summarize(clean, trials, selected, scopes)
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in [("clean", clean), ("trials", trials), ("sample", selected)]:
        write_csv(dest/f"{name}.csv", data)
    (dest/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    if list(scopes) == list(LIMITS):
        metadata = json.loads((work/"models.json").read_bytes())
        assert len(outputs) == metadata["n_inputs"]
        assert digest((work/"outputs.jsonl").read_text()) == metadata["sha_outputs"]
        (dest/"models.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "work", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--scopes", nargs="+", choices=LIMITS, default=list(LIMITS))
    run(**vars(p.parse_args()))
