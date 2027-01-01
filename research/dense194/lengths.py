"""Exploratory paired trials at a shorter cover or one more byte."""

from __future__ import annotations

import json
from pathlib import Path
import random
from time import perf_counter
import argparse

from wassermark.meaning_editor import Editor, sentences
from wassermark.meaning_expand import _proposals
from wassermark.meaning_native import propose, checked_write
from wassermark.meaning_syntax import parse_session
from wassermark.meaning_text import Edit, words
from wassermark.meaning_boundary import bound
from research.meaning_native.experiment import trials
from .baselines import dataset
from .eval import joined
from .attacks import status


def shortened(text, target):
    choices = []
    count = 0
    for off, s in sentences(text):
        count += len(words(s))
        choices.append((abs(count - target), off + len(s)))
        if count >= target:
            break
    return text[: min(choices)[1]] if choices else text


def run(folder, inp, base, out, preliminary=False):
    editor = Editor(folder, threads=1)
    previous = set()
    if out.exists():
        previous = {(r["id"], r["setting"]) for r in map(json.loads, out.read_text().splitlines())}
    with out.open("a") as stream:
        for doc, original in dataset(inp):
            short = shortened(original, 750)
            raw = next(trials(doc))[1]
            extra = random.Random(1945000 + int(doc)).randbytes(5).hex()
            for group, text, msg in (("short", short, raw), ("long", original, extra)):
                if (doc, group) in previous:
                    continue
                tic = perf_counter()
                if group == "short":
                    base_edits = [e for v in propose(editor, text).values() for e in v]
                else:
                    cache = json.loads((base / (doc + ".json")).read_text())
                    base_edits = [Edit(**e) for v in cache["pools"].values() for e in v]
                with parse_session():
                    banks = {
                        "old": joined(text, base_edits),
                        "new": joined(
                            text, base_edits + _proposals(text, folder, strict=not preliminary)
                        ),
                    }
                entry = dict(id=doc, setting=group, words=len(words(text)))
                for name, bank in banks.items():
                    p = checked_write(text, msg, bank)
                    entry[name] = status(p.text, msg) if p and p.edits else "refused"
                    entry[name + "_capacity"] = bound(text, bank)
                entry["seconds"] = round(perf_counter() - tic, 3)
                print(json.dumps(entry), file=stream, flush=True)
                print(doc, group, entry["old"], entry["new"], entry["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("folder", "inp", "base", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--preliminary", action="store_true")
    run(**vars(p.parse_args()))
