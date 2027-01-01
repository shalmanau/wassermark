"""One additional structural observation, checked on already opened articles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wassermark.meaning_contrast import Contrast, _edge, _node
from wassermark.meaning_text import SEED, _digest

from . import bench
from .pilot import data
from .second import CASES, SETS

COHORTS = ("coverage", "holdout", "monitor", "test", "news")
PROFILES = ("G", "I", "raw", "C")


class Coordinate(Contrast):
    def __init__(self, p, key=SEED):
        super().__init__(p, key + b"/coordinate195-v1")

    def _links(self, left, seq, right):
        out = 0
        for word in (*seq, right):
            if word and _node(word):
                out ^= _digest(self.key, b"node:" + word.encode())
            if (word == "и" and len(left) >= 5) or _edge(left, word):
                out ^= _digest(self.key, b"edge:" + left.encode() + b"\0" + word.encode())
            left = word
        return out


def run(root, base):
    SETS.update(CASES)
    rows = {name: list(data(root, name, base)) for name in COHORTS}
    save = base / "covers"
    save.mkdir(exist_ok=True, parents=True)
    for model in PROFILES:
        for index in range(3):
            for name in COHORTS:
                dest = base / f"{name}-{model}-32-1000-{index}-8-0.json"
                if dest.exists():
                    continue
                print(name, flush=True)
                for _, result in bench.benchmark(
                    rows[name], [model], base, 32, 1000, 8, index, save
                ):
                    dest.write_text(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("base", type=Path)
    args = a.parse_args()
    run(args.root, args.base)
