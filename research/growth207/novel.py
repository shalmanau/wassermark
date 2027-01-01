"""Remove new variants expressible by paths through the original option bank."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache

from wassermark.meaning_boundary import columns
from wassermark.meaning_native import _span_key, prepare, safe_bank
from wassermark.meaning_text import SEED, WIDTH, _Profile, _pieces, words


def novel(text, bank, candidates):
    profile = _Profile(_pieces(text), False, SEED)
    parts = profile.p
    choices, old = columns(profile, bank, WIDTH)
    edges = defaultdict(list)
    for c, e in zip(choices, old, strict=True):
        edges[c.start // 2].append((c.start, c.end, words(e.text)))

    def sentences_key(c, e):
        i, j = c.start // 2, c.end // 2
        group = parts.groups[i]
        a = bisect_left(parts.groups, group)
        b = bisect_right(parts.groups, group)
        return a, b, parts.tokens[a:i] + words(e.text) + parts.tokens[j:b]

    def reachable(a, b, target):
        @lru_cache(maxsize=None)
        def walk(i, p, left):
            if i == b:
                return p == len(target)
            if p >= len(target):
                return False
            if parts.tokens[i] == target[p] and walk(i + 1, p + 1, 0):
                return True
            for start, end, value in edges[i]:
                q = p + len(value)
                if start >= left and value == target[p:q] and walk(end // 2, q, end):
                    return True
            return False

        return walk(a, 0, 0)

    raw = safe_bank(text, prepare(text, candidates, compose=False))
    choices, new = columns(profile, raw, WIDTH)
    keys = {_span_key(text, e) for e in bank}
    seen = set()
    for c, e in zip(choices, new, strict=True):
        if _span_key(text, e) in keys:
            continue
        key = sentences_key(c, e)
        if key not in seen and not reachable(*key):
            seen.add(key)
            yield e
