"""Verify the frozen text digest, embed one item at a time, cache only locally."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np

from wassermark.minilm import MiniLM
from .pilot import HERE


def load_items(file):
    meta = json.loads((HERE / "reserve.json").read_text())
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["text_sha256"]:
        raise ValueError("the reserve changed")
    rows = [json.loads(row) for row in raw.splitlines()]
    if len(rows) != meta["pairs"]:
        raise ValueError("wrong number of rows")
    ordering = np.random.default_rng(541072).permutation(len(rows))
    return {lang: [rows[i][j] for i in ordering] for j, lang in ((2, "en"), (3, "de"))}


def part_path(root, lang, begin, lines):
    digest = hashlib.sha256(json.dumps(lines, ensure_ascii=False).encode()).hexdigest()
    return root / f"{lang}-{begin:05d}-{digest}.npy"


def vectors(root, lang, texts, model=None):
    chunks = []
    start = process_time()
    for i in range(0, len(texts), 256):
        lines = texts[i:i+256]
        path = part_path(root, lang, i, lines)
        if path.exists():
            x = np.load(path, allow_pickle=False)
        elif model is not None:
            x = np.stack([model.encode(line) for line in lines])
            temp = path.with_suffix(".partial")
            with temp.open("wb") as stream:
                np.save(stream, x, allow_pickle=False)
            temp.replace(path)
        else:
            raise ValueError("embeddings are incomplete")
        if x.shape != (len(lines), 384) or not np.allclose(np.linalg.norm(x, axis=1), 1., atol=1e-5):
            raise ArithmeticError("invalid vector cache")
        chunks.append(x)
        if model is not None and (i % 1024 == 0 or i + len(lines) == len(texts)):
            print(lang, i + len(lines), "/", len(texts), round(process_time() - start, 1),
                  "CPU seconds", flush=True)
    return np.concatenate(chunks, axis=0)


class Frozen:
    def __init__(self, items, root):
        self.items = {}
        for lang, texts in items.items():
            rows = vectors(root, lang, texts)
            for x, vector in zip(texts, rows, strict=True):
                if x in self.items:
                    raise ValueError("duplicate item")
                self.items[x] = vector

    def encode(self, text):
        return self.items[text]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "model", "directory"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    items = load_items(args.input)
    model = MiniLM(args.model)
    for lang, texts in items.items():
        vectors(args.directory, lang, texts, model)


if __name__ == "__main__":
    main()
