"""Exact minimum-cost S97 sender with boundary-dependent adjacent choices."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from research.meaning_joint import codec, byte_codec
from wassermark.abstract_code import split


@lru_cache(maxsize=16384)
def parsed(text):
    return tuple(split(text))


@dataclass(frozen=True)
class Variant:
    english: str
    cost: int


def separate(left, right):
    for a in left:
        for b in right:
            if parsed(a.english+' '+b.english) != parsed(a.english)+parsed(b.english):
                return False
    return True


def blocks(rows, translate):
    """Enumerate adjoining choices jointly whenever their segmentation can interact."""
    groups = []
    max_dist = 0
    for i, row in enumerate(rows):
        if i >= codec.POSITIONS and len(row) != 1:
            raise ValueError('The tail must not be changed')
        choices = []
        distances = []
        for j, phrase in enumerate(row):
            dist = codec.distance(codec.words(row[0]), codec.words(phrase))
            distances.append(dist)
            cost = (((int(j != 0)*codec.LIMIT+dist) << codec.SHIFT) + (j << (2*i)))
            choices.append(Variant(translate(phrase), cost))
        max_dist += max(distances)
        if groups and not separate(groups[-1], choices):
            previous = groups.pop()
            choices = [Variant(a.english+' '+b.english, a.cost+b.cost)
                       for a in previous for b in choices]
        groups.append(choices)
    assert max_dist < codec.LIMIT
    return groups


def optimum(rows, width):
    """Exact minimum total cost for every XOR, one choice per row."""
    inf = 1 << 60
    states = np.arange(1 << width, dtype=np.int64)
    dp = np.full(states.shape, inf, dtype=np.int64)
    dp[0] = 0
    for row in rows:
        updated = np.full_like(dp, inf)
        for tag, cost in row.items():
            np.minimum(updated, dp[states ^ tag]+cost, out=updated)
        dp = updated
    return [int(x) if x < inf else None for x in dp]


def solve(groups, canonical, mode, seed, bits):
    module = {4:codec, 8:byte_codec}[bits]
    rows = []
    removed = 0
    for group in groups:
        options = {}
        for variant in group:
            mapped = canonical.mapped(variant.english, mode)
            if mapped is None or (not mapped and mode != 'skip'):
                removed += 1
                continue
            tag = module.signature(codec.words(mapped), seed)
            options[tag] = min(options.get(tag, variant.cost), variant.cost)
        rows.append(options)
    table = optimum(rows, bits+7)
    pad = module.offset(seed)
    masks, edits, dist = [], 0, 0
    for target in range(1 << bits):
        cost = table[target ^ pad]
        if cost is None:
            masks.append(-1)
            continue
        masks.append(cost & codec.LOW)
        count, change = divmod(cost >> codec.SHIFT, codec.LIMIT)
        assert count == sum(bool(j) for j in codec.choices(masks[-1]))
        edits += count
        dist += change
    return dict(seed=seed, bits=bits, mode=mode, masks=masks, edits=edits, distance=dist,
                empty_blocks=sum(not row for row in rows), removed=removed,
                syndromes=sum(v is not None for v in table))


def surface(rows, mask):
    return ' '.join(row[j] for row,j in zip(rows, codec.choices(mask)+[0]*(len(rows)-codec.POSITIONS),
                                              strict=True))
