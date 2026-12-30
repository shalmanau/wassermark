"""S89-B independent one-byte protocol, no article data used by the reader."""
from dataclasses import dataclass
from functools import lru_cache, reduce
import hashlib
from operator import xor

import numpy as np

from .codec import LOW, admissible, enumerate_rows, join_halves, pack, words

WIDTH = 15
MASK = (1 << WIDTH) - 1
VALUES = 256


@lru_cache(maxsize=65536)
def label(token, seed):
    data = f's89|{seed}|{token}'.encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), 'little') & MASK


def signature(tokens, seed):
    return reduce(xor, (label(w, seed) for w in tokens), 0)


@lru_cache(maxsize=32)
def offset(seed):
    return int(np.random.default_rng([seed, 89]).integers(0, MASK + 1))


@dataclass(frozen=True)
class ByteReader:
    seed: int

    def __call__(self, text):
        tokens = words(text)
        if not admissible(tokens):
            return None
        answer = signature(tokens, self.seed) ^ offset(self.seed)
        return answer if answer < VALUES else None


def count_pairs(rows, start):
    """Match all 22 non-payload bits first, retaining multiplicity of each half."""
    middle = len(rows)//2
    lx, _ = enumerate_rows(rows[:middle])
    rx, _ = enumerate_rows(rows[middle:], middle)

    def constraints(pair):
        first, second = pair & MASK, pair >> WIDTH
        return (first ^ second) | ((first >> 8) << WIDTH)

    need = constraints(start ^ lx)
    supplied = constraints(rx)
    order = np.argsort(supplied)
    available = supplied[order]
    low = np.searchsorted(available, need, side='left')
    high = np.searchsorted(available, need, side='right')
    histogram = np.zeros(VALUES, dtype=np.int64)
    for i in np.flatnonzero(high > low):
        result = start ^ lx[i] ^ rx[order[low[i]:high[i]]]
        payload = result & MASK
        assert np.all(payload < VALUES) and np.all(payload == result >> WIDTH)
        histogram += np.bincount(payload, minlength=VALUES)
    assert histogram.sum() == np.sum(high-low)
    return histogram.tolist()


def solve_byte(base, edits, seed, views):
    assert views in (('clean',), ('clean','mt'))
    start = pack((base[c] ^ offset(seed) for c in views), WIDTH)
    targets = [start ^ pack([v]*len(views), WIDTH) for v in range(VALUES)]
    rows = [[(pack((delta[c] for c in views), WIDTH), cost) for delta,cost in group]
            for group in edits]
    assert len(rows) <= 15 and all(1 <= len(row) <= 4 and row[0] == (0,0) for row in rows)
    assert sum(max(cost for _,cost in row) for row in rows) < 65536
    best = list(join_halves(rows, targets))
    masks = [-1 if v is None else v & LOW for v in best]
    counts = count_pairs(rows, start) if len(views) == 2 else None
    if counts is not None:
        assert all((n > 0) == (m >= 0) for n,m in zip(counts, masks, strict=True))
    return masks, counts
