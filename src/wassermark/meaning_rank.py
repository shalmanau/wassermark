"""Rank-trained local observations. No data or text from a sender is retained."""

from __future__ import annotations

import json
from importlib.resources import files

from .meaning_skeleton import Skeleton
from .meaning_text import _digest, SEED

RULES = frozenset(
    json.loads(files(__package__).joinpath("meaning_rank.json").read_bytes())
)


def shape(a):
    if not a:
        return "!"
    if a.isdecimal():
        return "#"
    if a.isascii():
        return "L"
    return str(len(a)) if len(a) < 4 else "X"


def features(a, b):
    # Return (condition, observed detail). Empty detail keeps only parity
    # of the trigger. A detailed observation preserves local rank.
    if b:
        yield ("W" + b, "")
        if len(b) >= 4 and not b.isdecimal():
            for n in (2, 3, 4):
                z = b[-n:]
                yield ("B" + z, "")
                yield ("S" + z, b)
            yield ("F" + b[:4], b)
    x, y = shape(a), shape(b)
    r = a + " " + b
    yield ("L" + a, r)
    yield ("R" + b, r)
    yield ("Y" + y + a, r)
    yield ("X" + x + b, r)
    yield ("T" + x + y, r)
    yield ("y" + y + a, "")
    yield ("x" + x + b, "")
    yield ("t" + x + y, "")
    if len(a) >= 4:
        yield ("A" + y + a[-2:], r)
    if len(b) >= 4:
        yield ("C" + x + b[-2:], r)
    if len(a) >= 4 and len(b) >= 4:
        for i in (1, 2):
            if a[-i:] == b[-i:]:
                yield ("D" + str(i), r)
                yield ("d" + str(i), "")
    # Compare head and tail of sentences only as categories.
    if not a or not b:
        w = a or b
        if len(w) >= 4:
            yield ("h" + str(int(not a)) + w[-2:], "")
    if a and b:
        if len(a) < 5:
            yield ("p" + a, b[-2:])
        if len(b) < 5:
            yield ("q" + b, a[-2:])


class Ranked(Skeleton):
    def __init__(self, p, rules=RULES):
        self.rules = rules
        super().__init__(p, SEED + b"/dimension201")

    def _links(self, left, seq, right):
        x = 0
        for word in (*seq, right):
            for gate, detail in features(left, word):
                if gate in self.rules:
                    x ^= _digest(self.key, (gate + "\0" + detail).encode())
            left = word
        return x
