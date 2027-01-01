"""I195, an extra layer of observable terms for the I194 sparse projection.

Fit only on alternative phrasings whose I194 terms were indistinguishable.
The stored terms filter observations. They neither rewrite input nor select
a message format. See research/invariant194 for training and evaluation.
"""

from __future__ import annotations

import json
from importlib.resources import files

from .meaning_invariant import _RULES, Invariant, _active, _label, _shape
from .meaning_text import SEED, _digest

_EXTRA = frozenset(json.loads(files(__package__).joinpath("meaning_contrast.json").read_bytes()))
_COMBINED = _RULES | _EXTRA


def _node(word):
    if "W" + _label(word) in _COMBINED:
        return True
    return len(word) >= 5 and (
        "F" + word[:4] in _EXTRA or "H" + word[-4:] in _EXTRA or "K" + word[-3:] in _EXTRA
    )


def _edge(a, b):
    # The frozen second layer contains only L, R, P, Q, S and U edge gates.
    if _active(a, b):
        return True
    u, v = _label(a), _label(b)
    return (
        "R" + u in _EXTRA
        or "L" + v in _EXTRA
        or "P" + _shape(b) + u in _EXTRA
        or "Q" + _shape(a) + v in _EXTRA
        or len(a) > 4
        and "S" + a[-3:] in _EXTRA
        or len(b) > 4
        and "U" + b[-3:] in _EXTRA
    )


class Contrast(Invariant):
    """Count each selected node and directed edge once, even if both layers agree."""

    def __init__(self, p, key=SEED):
        super().__init__(p, key + b"/contrast195")

    def _links(self, left, seq, right):
        value = 0
        for word in (*seq, right):
            if word and _node(word):
                value ^= _digest(self.key, b"node:" + word.encode())
            if _edge(left, word):
                value ^= _digest(self.key, b"edge:" + left.encode() + b"\0" + word.encode())
            left = word
        return value
