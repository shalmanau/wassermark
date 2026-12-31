"""Reproduce the successful writes on previous refusals for full-text review."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from pathlib import Path

from research.meaning_attested.documents import documents
from research.meaning_native.experiment import trials
from wassermark import meaning_attested as source, meaning_native as native


def inspect(root, output):
    output.mkdir(parents=True, exist_ok=True)
    for check, phase in ((False, "tuning"), (True, "check")):
        path = Path(__file__).with_name(phase + "-results.tsv")
        with path.open(encoding="utf-8") as file:
            gains = {
                (r["group"], int(r["index"])): int(r["plus"])
                for r in csv.DictReader(file, delimiter="\t")
                if int(r["plus"]) and not int(r["base"])
            }
        for group, index, did, text, old in documents(root, check):
            key = (group, index)
            if key not in gains:
                continue
            _, message = next(trials(did))
            if native.write(text, message, native.prepare(text, old)):
                raise ValueError(f"Original refusal not reproduced for {key}")
            combined = native.prepare(text, old + source.edits(text, root / "release"))
            packet = native.write(text, message, combined)
            if not packet or len(packet.edits) != gains.pop(key):
                raise ValueError(f"New write not reproduced for {key}")
            review = (
                packet.text
                + "\n\n"
                + "".join(
                    f"{e.kind}\t{text[e.start : e.end]} → {e.text}\n"
                    for e in packet.edits
                )
            )
            name = f"{group}-{index}.txt"
            (output / name).write_text(review, encoding="utf-8")
            print(name, sha256(review.encode()).hexdigest())
        if gains:
            raise ValueError(f"Missing articles: {gains}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    inspect(args.root, args.output)
