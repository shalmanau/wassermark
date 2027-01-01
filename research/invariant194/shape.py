"""Exploratory order-sensitive supplements. No change to I194 or I195."""

from __future__ import annotations

import argparse
from pathlib import Path

from wassermark.meaning_contrast import Contrast, _edge
from wassermark.meaning_invariant import Invariant, _active
from wassermark.meaning_text import SEED, _digest

from .extra import expansion
from .pilot import data
from .search import evaluate
from .second import CASES, SETS


class Geometry(Invariant):
    def __init__(self, p, params, key=SEED):
        super().__init__(p, key)
        self.params = params
        self.extra = "c" in params
        if self.extra:
            self.ref = Contrast(p, key)
            self.ref.key = self.key
        self.width = int(params[-1]) if params[-1].isdigit() else 0

    def _links(self, left, seq, right):
        out = self.ref._links(left, seq, right) if self.extra else super()._links(left, seq, right)
        active = _edge if self.extra else _active
        params = self.params
        add = 0
        for word in (*seq, right):
            if (
                ("h" in params and not left)
                or ("l" in params and word == "и")
                or ("r" in params and left == "и")
                or (
                    "s" in params
                    and len(left) >= 5
                    and len(word) >= 5
                    and left[-2:] == word[-2:]
                    and left < word
                )
                or (
                    "t" in params
                    and len(left) >= 6
                    and len(word) >= 6
                    and left[-1:] == word[-1:]
                    and left < word
                )
                or ("u" in params and word == "и" and len(left) >= 5)
                or ("w" in params and word == "и" and len(left) >= 6)
                or ("z" in params and word == "и" and len(left) >= 7)
                or ("b" in params and not left and len(word) >= 4)
                or ("f" in params and not left and len(word) < 4)
                or ("d" in params and word == "и" and len(left) >= 4 and (not left.isascii()))
            ):
                if not active(left, word):
                    add ^= _digest(self.key, b"edge:" + left.encode() + b"\0" + word.encode())
            left = word
        if self.width:
            add = expansion(self.key, add & ((1 << self.width) - 1))
        return out ^ add


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("base", type=Path)
    a.add_argument(
        "--models",
        nargs="+",
        default=[
            "I",
            "raw",
            "J",
            "c",
            "hl",
            "hl3",
            "cl",
            "ch",
            "chl",
            "chl2",
            "chl3",
            "chu",
            "chd",
            "hr",
            "hlr",
            "hlr2",
            "hls",
            "hls3",
            "chus",
            "chut",
        ],
    )
    a.add_argument("--seeds", type=int, default=3)
    args = a.parse_args()
    SETS.update(CASES)
    rows = [
        row
        for subset in ("monitor", "test", "news", *CASES)
        for row in data(args.root, subset, args.base)
    ]
    evaluate(
        rows,
        args.models,
        args.base,
        args.seeds,
        factory=lambda target: lambda p: Geometry(p, target),
        save="transfer",
    )
