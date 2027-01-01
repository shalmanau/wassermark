"""Generate observer families. A gate can expose a class or the full event."""

from __future__ import annotations

from functools import lru_cache

from wassermark.meaning_skeleton import Skeleton
from wassermark.meaning_text import _digest, SEED


from wassermark.meaning_rank import features, shape


@lru_cache(maxsize=65536)
def cached(a, b):
    return tuple(features(a, b))


def delta(l, old, r, new):
    # Unchanged edges cancel before evaluating their observers.
    edges = set()
    for seq in (old, new):
        for pair in zip((l, *seq), (*seq, r)):
            if pair in edges:
                edges.remove(pair)
            else:
                edges.add(pair)
    diff = set()
    for a, b in edges:
        diff.symmetric_difference_update(cached(a, b))
    return diff


class Project(Skeleton):
    def __init__(self, p, active):
        super().__init__(p, SEED + b"/dimension201")
        self.active = active

    def _links(self, left, seq, right):
        x = 0
        for word in (*seq, right):
            for gate, detail in cached(left, word):
                if gate in self.active:
                    x ^= _digest(self.key, (gate + "\0" + detail).encode())
            left = word
        return x
