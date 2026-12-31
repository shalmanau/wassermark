"""Order of learned grammatical and lexical classes (S158).

The reader uses just the released word-class map and the final text. Each
unknown word is a single short or long placeholder. Distinct expressions can
therefore have identical readings even outside the text used to fit the map.
"""

from __future__ import annotations

import json
from importlib.resources import files

from .meaning_frame import deserialize, serialize
from .meaning_literal import literal, extract
from .meaning_text import _Profile, _digest, _polynomial_product, WIDTH, SEED, valid_message

TYPES = frozenset(json.loads(files(__package__).joinpath("meaning_carriers.json").read_bytes()))
CHECK = 14


def classify(word):
    if not word or word in TYPES:
        return word
    if word.isnumeric():
        return "#"
    return "short" if len(word) < 4 else "*"


def frame(message):
    extra = literal(message)
    if extra:
        return extra[0] << 1, extra[1] + 1
    value, size = serialize(message)
    return value << CHECK, size + CHECK


def parse(value):
    if value & 1:
        return None
    if value & ((1 << CHECK) - 1):
        message = extract(value >> 1)
    else:
        message = deserialize(value >> CHECK, WIDTH - CHECK)
    if message and valid_message(message):
        raw, width = frame(message)
        if width <= WIDTH and raw == value & ((1 << width) - 1):
            return message
    return None


class Skeleton(_Profile):
    """Reuse group-level projection. No algebraic correction in this profile."""

    def __init__(self, p, key=SEED):
        super().__init__(p, True, key + b"/latent-classes/v1")

    def _links(self, left, seq, right):
        prev = classify(left).encode()
        out = 0
        for word in (*seq, right):
            label = classify(word).encode()
            out ^= _digest(self.key, b"edge:" + prev + b"\0" + label)
            prev = label
        return out

    def _symbol(self, i, v):
        # Repeated constructions can occur in many sentences. A 32-bit
        # coefficient family does not span a 46-bit record on equal edits.
        c = _digest(self.key, b"id:" + i.to_bytes(4, "little")) & ((1 << 96) - 1)
        return _polynomial_product(v, c | 1) & ((1 << WIDTH) - 1)

    def read(self):
        return parse(self.value()) if self.n else None
