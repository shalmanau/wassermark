"""Blind S89 decoder and exact sender. The reader does not import any article data."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache, reduce
import hashlib
from operator import xor
import re
import unicodedata

import numpy as np

SEEDS = (2027, 2039, 2053)
CHECKS = (0, 4, 7)
PAYLOAD = 4
MASK = (1 << 11) - 1
TOKEN = re.compile(r'[^\W_]+')


def words(text):
    return TOKEN.findall(unicodedata.normalize('NFKC', text).casefold().replace('ё', 'е'))


def admissible(tokens):
    if len(tokens) < 12:
        return False
    counts = Counter(tokens)
    return len(counts) >= 8 and any(n & 1 for n in counts.values())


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
class Reader:
    """An agreed protocol, one received string and no document metadata."""
    seed: int
    check: int

    def __post_init__(self):
        if self.check not in CHECKS:
            raise ValueError('Choose an agreed number of check bits')

    def __call__(self, text):
        tokens = words(text)
        if not admissible(tokens):
            return None
        answer = (signature(tokens, self.seed) ^ offset(self.seed)) & ((1 << (PAYLOAD+self.check))-1)
        return answer if answer < (1 << PAYLOAD) else None


def distance(a, b):
    """Levenshtein distance on normalized words."""
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j]+1, next_row[-1]+1, row[j-1]+int(x != y)))
        row = next_row
    return row[-1]


def eliminate(columns):
    pivots = {}

    def residual(value):
        while value and value.bit_length() in pivots:
            value ^= pivots[value.bit_length()]
        return value

    for column in columns:
        value = residual(column)
        if value:
            pivots[value.bit_length()] = value
    return len(pivots), residual


# 15 two-bit choice fields. In binary mode their ordering is identical to
# the unsigned order of a conventional 15-bit mask. Fields never overlap.
POSITIONS = 15
SHIFT = 2 * POSITIONS
LOW = (1 << SHIFT) - 1
LIMIT = 1 << 16


def choices(code):
    return [(code >> (2*i)) & 3 for i in range(POSITIONS)]


def enumerate_rows(rows, first=0):
    """All (XOR, sortable cost) combinations. Original has signature delta 0."""
    sig = np.zeros(1, dtype=np.int64)
    cost = np.zeros(1, dtype=np.int64)
    for i, row in enumerate(rows, first):
        sig = np.concatenate([sig ^ delta for delta, _ in row])
        cost = np.concatenate([cost + (((int(j > 0)*LIMIT + dist) << SHIFT) + (j << (2*i)))
                               for j, (_, dist) in enumerate(row)])
    return sig, cost


def join_halves(rows, targets):
    """Exact minimum per target subject to at most one change per position."""
    middle = len(rows)//2
    lx, lc = enumerate_rows(rows[:middle])
    rx, rc = enumerate_rows(rows[middle:], middle)
    order = np.lexsort((rc, rx))
    sorted_x = rx[order]
    best = order[np.r_[True, sorted_x[1:] != sorted_x[:-1]]]
    distinct, cost = rx[best], rc[best]
    for goal in targets:
        need = lx ^ goal
        pos = np.searchsorted(distinct, need).clip(max=len(distinct)-1)
        ok = distinct[pos] == need
        if not np.any(ok):
            yield None
        else:
            yield int((lc[ok] + cost[pos[ok]]).min())


def pack(blocks, width):
    mask = (1 << width) - 1
    return sum((int(x) & mask) << (width*i) for i, x in enumerate(blocks))


def solve(base, edits, seed, check, views):
    """One, two or three simultaneous views of the same four-bit payload.

    base[ch] is the unmodified article signature. edits[i][j] contains the
    per-channel XOR changes for that choice and the word edit distance.
    Choice 0 is always the original. Binary trials cross-check every reachable
    target by independent GF(2) elimination and exact enumeration.
    """
    assert check in CHECKS and 1 <= len(views) <= 3 and len(edits) <= POSITIONS
    width = PAYLOAD+check
    start = pack((base[ch] ^ offset(seed) for ch in views), width)
    targets = [start ^ pack([v]*len(views), width) for v in range(1 << PAYLOAD)]
    rows = [[(pack((delta[ch] for ch in views), width), cost) for delta, cost in group]
            for group in edits]
    assert all(1 <= len(row) <= 4 and row[0] == (0, 0) for row in rows)
    assert sum(max(cost for _, cost in row) for row in rows) < LIMIT
    columns = [delta for group in rows for delta, _ in group[1:]]
    rank, residual = eliminate(columns)

    # Remove the shared four-bit payload. Enforce equal readings between
    # channels and the zero prefix of the first. Remaining rank is the number
    # of freely variable message bits for a consistent binary system.
    def constraints(value):
        common = value & ((1 << PAYLOAD)-1)
        return value ^ pack([common]*len(views), width)

    fixed_rank, fixed_residual = eliminate([constraints(c) for c in columns])
    possible = int(fixed_residual(constraints(start)) == 0)
    upper = possible << (rank-fixed_rank)
    assert 0 <= rank-fixed_rank <= PAYLOAD
    assert upper == sum(residual(goal) == 0 for goal in targets)
    binary = all(len(row) <= 2 for row in rows)
    if binary:
        sums, penalties = enumerate_rows(rows)
        best = []
        for goal in targets:
            valid = penalties[sums == goal]
            multiplicity = 0 if residual(goal) else 1 << (len(columns)-rank)
            assert valid.size == multiplicity
            best.append(int(valid.min()) if valid.size else None)
    else:
        best = list(join_halves(rows, targets))
        assert all(cost is None or residual(goal) == 0 for goal, cost in zip(targets, best, strict=True))
    masks = []
    for goal, cost in zip(targets, best, strict=True):
        if cost is None:
            masks.append(-1)
            continue
        masks.append(cost & LOW)
        digits = choices(cost & LOW)
        actual = [row[digits[i]] for i, row in enumerate(rows)]
        assert reduce(xor, (x for x, _ in actual), 0) == goal
        assert (cost >> SHIFT) == LIMIT*sum(bool(c) for c in digits)+sum(d for _, d in actual)
    return dict(binary=binary, columns=len(columns), rank=rank,
                fixed_rank=fixed_rank, reachable_bound=upper, masks=masks)
