"""Form a review sheet from generated outputs, without decoder or writer labels."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from .protocol import CHANNELS, LIMITS, WRITERS, change, digest, packets


@dataclass(frozen=True)
class Replacement:
    number: int
    start: int
    before: str
    after: str

    @property
    def key(self):
        return digest(self.before + "\x00" + self.after)[:16]


def load_outputs(work):
    outputs = {}
    with (work / "outputs.jsonl").open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                raise ValueError("unfinished generation record")
            row = json.loads(line)
            key = row.pop("input")
            assert key not in outputs and set(row) == set(CHANNELS)
            outputs[key] = row
    return outputs


def replacements(packet, scope, channel, outputs):
    for number, (a, s) in packet.spans(scope):
        yield Replacement(number, a, s, outputs[digest(s)][channel])


def assemble(text, segments):
    parts = []
    end = 0
    for span in segments:
        a = span.start
        assert end <= a and text.startswith(span.before, a)
        parts.extend((text[end:a], span.after))
        end = a + len(span.before)
    return "".join(parts) + text[end:]


def sample(rows, outputs, scope):
    for writer in WRITERS:
        selected = [r for r in rows if r.writer == writer
                    and r.index < LIMITS[scope] and r.clean == "ok"]
        for channel in CHANNELS:
            n_items = 0
            for r in selected if scope == "local" else selected[:2]:
                k = 0
                for span in replacements(r, scope, channel, outputs):
                    if change(span.before, span.after) == "words":
                        yield (scope, writer, channel, r.index, span)
                        n_items += 1
                        k += 1
                        if scope == "full" and k == 3:
                            break
                if scope == "local" and n_items == 10:
                    break


def sheet(study, work, scopes):
    rows = list(packets(study))
    outputs = load_outputs(work)
    pairs = {}
    for scope in scopes:
        for *_, s in sample(rows, outputs, scope):
            pair = (s.before, s.after)
            assert pairs.setdefault(s.key, pair) == pair
    with (work/"review.txt").open("w") as stream:
        for key, (a, b) in sorted(pairs.items()):
            print(key, a, b, "", sep="\n", file=stream)
    print(len(pairs), "unique sentence pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--scopes", nargs="+", choices=LIMITS, default=list(LIMITS))
    sheet(**vars(p.parse_args()))
