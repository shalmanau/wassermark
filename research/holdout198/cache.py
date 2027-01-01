"""Generate each excerpt's candidate bank once. Payload is never an input."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from wassermark.meaning_editor import Editor, sentences
from wassermark.meaning_native import propose
from wassermark.meaning_text import Edit, words


def prefix(text, n):
    if n == 1000:
        return text
    ends = [i + len(s) for i, s in sentences(text)]
    end = min(ends, key=lambda e: (abs(len(words(text[:e])) - n), e))
    return text[:end]


def documents(source, start, stop, lengths):
    for index, line in enumerate(source.read_text().splitlines()[start:stop], start):
        item = json.loads(line)
        for n in lengths:
            yield index, item["id"], n, prefix(item["text"], n)


def fetch(path, text):
    data = json.loads(path.read_text())
    if data["hash"] != sha256(text.encode()).hexdigest():
        raise ValueError("the cache was computed for a different text")
    return [Edit(**e) for e in data["edits"]], data["seconds"]


def run(models, source, cache, start, stop, lengths, extra):
    if extra:
        from wassermark.meaning_expand import edits

        editor = None
    else:
        editor = Editor(models, threads=1)
    for index, did, n, text in documents(source, start, stop, lengths):
        dest = cache / str(n) / (did + ".json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            fetch(dest, text)
            continue
        tick = perf_counter()
        if extra:
            bank = edits(text, models)
        else:
            bank = [e for group in propose(editor, text).values() for e in group]
        elapsed = perf_counter() - tick
        data = dict(
            hash=sha256(text.encode()).hexdigest(),
            seconds=round(elapsed, 6),
            edits=[asdict(e) for e in bank],
        )
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False) + "\n")
        tmp.replace(dest)
        print(index + 1, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("models", "source", "cache"):
        p.add_argument(arg, type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=80)
    p.add_argument("--lengths", type=int, nargs="+", default=[1000, 750, 500])
    p.add_argument("--extra", action="store_true")
    run(**vars(p.parse_args()))
