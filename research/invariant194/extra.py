"""I195 prototypes. No change to the frozen I194 reader or fitted file."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from wassermark.meaning_invariant import Invariant, _active
from wassermark.meaning_text import SEED, WIDTH, _digest


@lru_cache(maxsize=32)
def expansion(key, value):
    """Lift 1–3 optional bits into a fixed vector space, independent of user input."""
    out = 0
    for bit in range(value.bit_length()):
        if value & (1 << bit):
            out ^= _digest(key, b"axis:" + bytes([bit]))
    return out


@dataclass(frozen=True)
class Tuning:
    start: bool = False
    coordinate: bool = False
    agree: int = 0
    width: int = 0
    rotate: bool = False


TUNINGS = {
    "base": Tuning(),
    "rot": Tuning(rotate=True),
    "coor": Tuning(coordinate=True),
    "head": Tuning(start=True),
    "ch": Tuning(True, True),
    "ch1": Tuning(True, True, 0, 1),
    "ch2": Tuning(True, True, 0, 2),
    "ch3": Tuning(True, True, 0, 3),
    "chrot": Tuning(True, True, rotate=True),
    "cha": Tuning(True, True, 2),
    "cha2": Tuning(True, True, 2, 2),
    "coora": Tuning(False, True, 2),
    "cha3rot": Tuning(True, True, 2, 3, True),
}


class Supplement(Invariant):
    def __init__(self, p, tuning, key=SEED):
        super().__init__(p, key)
        self.tuning = tuning

    def _links(self, left, seq, right):
        out = super()._links(left, seq, right)
        t = self.tuning
        add = 0
        for word in (*seq, right):
            if (
                t.coordinate
                and word == "и"
                or t.start
                and not left
                or t.agree
                and len(left) > 3
                and len(word) > 3
                and left[-t.agree :] == word[-t.agree :]
            ):
                if not _active(left, word):
                    add ^= _digest(self.key, b"edge:" + left.encode() + b"\0" + word.encode())
            left = word
        if t.width:
            add = expansion(self.key, add & ((1 << t.width) - 1))
        return out ^ add

    def _symbol(self, i, v):
        if self.tuning.rotate:
            s = i % WIDTH
            v = (v >> s) | ((v & ((1 << s) - 1)) << (WIDTH - s))
        return super()._symbol(i, v)
