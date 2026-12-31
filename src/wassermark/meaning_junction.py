"""Combine inflection classes with contextual resolution at conjunctions (S167)."""

import json
from importlib.resources import files

from .meaning_literal import accepts_flexible
from .meaning_skeleton import Skeleton
from .meaning_skeleton import frame as prior_frame
from .meaning_skeleton import parse as prior_parse
from .meaning_text import SEED, _digest

TYPES = frozenset(json.loads(files(__package__).joinpath("meaning_junctions.json").read_bytes()))
PIVOTS = frozenset("и или либо а но также однако так еще вместе".split())
TAG = 0x9ED
CHECK = 12


def symbol(word):
    if not word or word in TYPES:
        return word
    if word.isnumeric():
        return "#"
    return "short" if len(word) < 4 else "*"


def pair(a, b):
    if a in PIVOTS or b in PIVOTS:
        return a, b
    return symbol(a), symbol(b)


def frame(message):
    if accepts_flexible(message):
        return (int(message, 16) << CHECK) | TAG, CHECK + 32
    return prior_frame(message)


def parse(value):
    if value & ((1 << CHECK) - 1) == TAG:
        return format((value >> CHECK) & ((1 << 32) - 1), "08x")
    message = prior_parse(value)
    if message and not accepts_flexible(message):
        return message
    return None


def eligible(words, width):
    """S168. Extra readings only on documents with plausible word budgets."""
    return words >= 12 * width


class Junction(Skeleton):
    def __init__(self, p, key=SEED):
        super().__init__(p, key + b"/junction/v1")

    def _links(self, left, seq, right):
        out = 0
        for word in (*seq, right):
            a, b = pair(left, word)
            out ^= _digest(self.key, b"edge:" + a.encode() + b"\0" + b.encode())
            left = word
        return out

    def read(self):
        m = parse(self.value()) if self.n else None
        if m and eligible(len(self.p.tokens), frame(m)[1]):
            return m
        return None
