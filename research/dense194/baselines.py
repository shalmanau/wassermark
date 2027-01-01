"""Recompute the original local editorial options, never using a message."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from wassermark.meaning_editor import Editor
from wassermark.meaning_native import propose, prepare, safe_bank
from wassermark.meaning_boundary import bound


def emit(data, path):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def dataset(input_file):
    for line in input_file.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if not str(item["id"]).isdecimal():
            raise ValueError("Numeric article id expected")
        yield str(item["id"]), item["text"]


def run(folder, input_file, output):
    editor = Editor(folder, threads=1)
    output.mkdir(exist_ok=True, parents=True)
    for doc, text in dataset(input_file):
        start = perf_counter()
        pools = propose(editor, text)
        bank = safe_bank(text, prepare(text, (e for group in pools.values() for e in group)))
        sec = perf_counter() - start
        row = dict(
            sha=sha256(text.encode()).hexdigest(),
            pools={k: [asdict(e) for e in v] for k, v in pools.items()},
            seconds=sec,
            bank=[asdict(e) for e in bank],
            capacity=bound(text, bank),
        )
        emit(row, output / (doc + ".json"))
        print(doc, len(bank), round(row["capacity"], 2), round(sec, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("folder", "input_file", "output"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
