"""Measure potential of a morphology-based coordinate gate on old corpora."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from wassermark.meaning_contrast import Contrast, _edge
from wassermark.meaning_invariant import Invariant, _active
from wassermark.meaning_text import SEED, _digest, _pieces

from .extra import expansion
from .pilot import data
from .search import evaluate
from .second import CASES, SETS


@lru_cache(maxsize=1)
def analyser():
    from pymorphy3 import MorphAnalyzer

    return MorphAnalyzer()


@lru_cache(maxsize=100000)
def role(x):
    if len(x) < 4 or not x.isalpha() or x.isascii():
        return None
    t = analyser().parse(x)[0].tag
    if t.POS == "NOUN":
        return ("n", str(t.case), str(t.number))
    if t.POS in {"ADJF", "PRTF"}:
        return ("a", str(t.case), str(t.number), str(t.gender))
    if t.POS in {"VERB", "INFN"}:
        return ("v", str(t.tense), str(t.number), str(t.gender))
    if t.POS == "ADVB":
        return ("d",)
    return None


def fit(rows):
    counter = defaultdict(Counter)
    for _, text, bank in rows:
        for w in set(_pieces(text).tokens):
            if len(w) >= 4:
                for size in (2, 3, 4, 5):
                    counter[w[-size:]][role(w)] += 1
    return {k: v.most_common(1)[0][0] for k, v in counter.items() if v.total() >= 4}


class Pairs(Invariant):
    def __init__(self, p, params, key=SEED, lookup=role):
        super().__init__(p, key)
        self.params = params
        self.extra = "c" in params
        self.lookup = lookup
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
            u, v = self.lookup(left), self.lookup(word)
            if (
                ("h" in params and not left)
                or ("l" in params and word == "и")
                or ("r" in params and left == "и")
                or (
                    u is not None
                    and u == v
                    and ("s" not in params or u[0] in "na")
                    and ("p" not in params or left < word)
                )
                or ("a" in params and u is not None and v is not None and u[0] == v[0] == "a")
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
        default=["m", "p", "ph", "phl", "pshl", "mh", "mh2", "cm", "cp", "cph", "cphl", "cphl2"],
    )
    a.add_argument("--seeds", type=int, default=3)
    a.add_argument("--approx", action="store_true")
    args = a.parse_args()
    SETS.update(CASES)
    rows = [
        row
        for subset in ("monitor", "test", "news", *CASES)
        for row in data(args.root, subset, args.base)
    ]
    if args.approx:
        subset = [row for part in ("train", "dev") for row in data(args.root, part, args.base)]
        lex = fit(subset)

        @lru_cache(maxsize=100000)
        def approx(w):
            if len(w) >= 4:
                for size in (5, 4, 3, 2):
                    if w[-size:] in lex:
                        return lex[w[-size:]]
            return None

        get = approx
    else:
        get = role
    evaluate(
        rows,
        args.models,
        args.base,
        args.seeds,
        factory=lambda target: lambda p: Pairs(p, target, lookup=get),
        save="approx" if args.approx else "morph",
    )
