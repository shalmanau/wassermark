"""S4: transmit 0, 8 or 16 bits by ordering interchangeable text items.

Do not apply to a ranked list, a procedure, or sentences in a narrative.
See research/payload_wide/THEORY.md for assumptions and finite-sample proofs.
No network, model, or dictionary is required for the exact mode.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import itertools
from math import factorial, gcd, isfinite
import operator
import unicodedata

import numpy as np


MIN_ITEMS = 10
MAX_ITEMS = 24
SHORT = 257               # marker only, then all 256 one-byte messages
LONG = 1 << 16
Key = int | bytes
Ranker = Callable[[str], float]


@dataclass(frozen=True)
class WideHit:
    """Value is usable only on detection, bits=0 denotes the service marker.

    The guess fields retain a unique candidate for evaluation without a
    threshold. A tied result is always an erasure. 'p' controls the search
    across all widths supported at the observed length.
    """

    detected: bool
    value: int | None
    bits: int | None
    p: float
    reason: str
    guess_value: int | None
    guess_bits: int | None
    mode: str


def _integer(x, name):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return operator.index(x)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _rng(key: Key, lane: int, n: int):
    # Reproducible, separate simulation streams. No secrecy assumption.
    if isinstance(key, bytes):
        if not key:
            raise ValueError("the byte key must be nonempty")
        seed = [418217, lane, n, 1, len(key), *key]
    else:
        value = _integer(key, "key")
        if value < 0:
            raise ValueError("key must be nonnegative")
        seed = [418217, lane, n, 0, value]
    return np.random.Generator(np.random.PCG64(seed))


def semantic_ranker(model, key: Key, *, dim: int = 384) -> Ranker:
    """Independent, item-only projection for a model such as MiniLM.

    The callable must use the same frozen tokenizer, model and arithmetic
    at both ends. In particular, do not quantize jointly across the list.
    """
    direction = _rng(key, 1, dim).standard_normal(dim)

    def score(item: str) -> float:
        x = np.asarray(model.encode(item), dtype=np.float64)
        if x.shape != (dim,):
            raise ValueError("unexpected embedding dimension")
        return float(x @ direction)

    return score


def canonical(item: str) -> str:
    if not isinstance(item, str):
        raise ValueError("each item must be text")
    value = " ".join(unicodedata.normalize("NFKC", item).casefold().split())
    if not value:
        raise ValueError("empty item")
    return value


def _size(n):
    if not MIN_ITEMS <= n <= MAX_ITEMS:
        raise ValueError(f"expected {MIN_ITEMS} to {MAX_ITEMS} items")
    return SHORT + (LONG if n >= 13 else 0)


def _label(value, bits, n):
    _size(n)
    if bits is None:
        if value is None:
            bits = 0
        else:
            bits = 8 if _integer(value, "value") < 256 else 16
    bits = _integer(bits, "bits")
    if bits == 0:
        if value is not None:
            raise ValueError("a marker without data must have value=None")
        return 0
    if bits not in (8, 16):
        raise ValueError("bits must be 0, 8 or 16")
    if bits == 16 and n < 13:
        raise ValueError("a 16-bit value requires at least 13 items")
    value = _integer(value, "value")
    if not 0 <= value < 1 << bits:
        raise ValueError("value is outside the chosen bit width")
    return (1 if bits == 8 else SHORT) + value


def _parse(label):
    if label == 0:
        return None, 0
    if label < SHORT:
        return label - 1, 8
    return label - SHORT, 16


def _ball(n):
    return 1 + (n - 1) ** 2


def exact_p(n: int, *, corrected: bool = True, bits: int | None = None) -> float:
    """Unconditional exact-branch null mass under a uniform permutation."""
    n = _integer(n, "n")
    if n == 13 and corrected and bits in (0, 8):
        # All exact centers plus the noncentral short-message matches.
        return (_size(n) + SHORT * (_ball(n) - 1)) / factorial(n)
    return _size(n) * (_ball(n) if corrected else 1) / factorial(n)


@lru_cache(maxsize=MAX_ITEMS)
def _layout(n):
    _size(n)
    sizes = tuple(len(range(c, n, 3)) for c in range(3))
    r0, r1, r2 = map(factorial, sizes)
    capacity = r0 * r1 * r2 // (1 if n == 13 else 2)
    # Public affine reindexing keeps early consecutive labels dispersed.
    step = (capacity * 618033988749894848) // 10**18
    while gcd(step, capacity) != 1:
        step += 1
    return sizes, capacity, step, capacity // 17, pow(step, -1, capacity)


def _unrank(length, rank):
    available = list(range(length))
    out = []
    parity = 0
    for i in reversed(range(length)):
        j, rank = divmod(rank, factorial(i))
        out.append(available.pop(j))
        parity ^= j & 1
    return out, parity


def _reflect(x):
    # For 13 items the two nonzero residue classes have equal size.
    residue = x % 3
    return (x + (residue == 1)) - (residue == 2)


def _code(n, label):
    sizes, capacity, step, offset, _ = _layout(n)
    if not 0 <= label < _size(n):
        raise ValueError("invalid code index")
    total = (offset + step * label) % capacity
    mirror = n == 13 and total % 2
    if n == 13:
        total //= 2
    hi, r2 = divmod(total, factorial(sizes[2]) // 2)
    r0, r1 = divmod(hi, factorial(sizes[1]))
    ranks = (r0, r1, 2 * r2)
    result = np.empty(n, dtype=np.int16)
    parity = 0
    for c, (size, rank) in enumerate(zip(sizes, ranks)):
        values, sign = _unrank(size, rank)
        parity ^= sign
        if c == 2 and parity:
            values[-2], values[-1] = values[-1], values[-2]
        result[c::3] = [3 * v + c for v in values]
    return _reflect(result) if mirror else result


def _index(word):
    """Inverse on residue-preserving permutations only."""
    n = len(word)
    sizes, capacity, _, offset, inv = _layout(n)
    mirror = n == 13 and word[1] % 3 == 2
    if mirror:
        word = _reflect(word)
    parity = 0
    total = 0
    for c, size in enumerate(sizes):
        rank = 0
        pool = list(range(c, n, 3))
        for value in word[c::3]:
            digit = pool.index(int(value))
            rank = rank * len(pool) + digit
            parity ^= digit & 1
            pool.pop(digit)
        if c < 2:
            total = total * factorial(size) + rank
        else:
            total = total * (factorial(size) // 2) + rank // 2
    if parity:
        return None
    if n == 13:
        total = 2 * total + int(mirror)
    label = ((total - offset) * inv) % capacity
    return label if label < _size(n) else None


@lru_cache(maxsize=MAX_ITEMS)
def _moves(n):
    result = []
    for i in range(n):
        for j in range(n):
            if i == j or j == i - 1:  # include each adjacent swap just once
                continue
            row = list(range(n))
            row.insert(j, row.pop(i))
            result.append(row)
    result = np.asarray(result, dtype=np.uint8)
    result.setflags(write=False)
    return result


def _hard(word):
    n = len(word)
    residues = np.arange(n) % 3
    if np.array_equal(word % 3, residues) or (
            n == 13 and np.array_equal(word % 3, (-residues) % 3)):
        # A nontrivial translocation shifts another symbol by exactly 1.
        return _index(word), "center"
    neighbors = word[_moves(n)]
    mod = neighbors % 3
    valid = np.all(mod == residues, axis=1)
    if n == 13:
        valid |= np.all(mod == ((-residues) % 3), axis=1)
    for row in neighbors[valid]:
        label = _index(row)
        if label is not None:
            return label, "corrected"
    return None, "outside"


@lru_cache(maxsize=MAX_ITEMS)
def _footrule(n):
    """Cumulative counts by half the L1 distance between the ranks."""
    level = {(0, 0): 1}
    for t in range(n):
        nxt = defaultdict(int)
        for (h, d), count in level.items():
            for new, weight in ((h + 1, 1), (h, 2 * h + 1), (h - 1, h * h)):
                if 0 <= new <= n - t - 1:
                    nxt[new, d + new] += weight * count
        level = nxt
    return tuple(itertools.accumulate(level[0, d] for d in range(n * n // 4 + 1)))


def _intersection(n, d):
    return 1 + (n - 1) * int(d >= 1) + 2 * sum(
        n - k for k in range(2, min(d, n - 1) + 1)
    )


@lru_cache(maxsize=8)
def _permutations(size):
    table = np.array(list(itertools.permutations(range(size))), dtype=np.uint8)
    parity = np.zeros(len(table), dtype=np.int64)
    for j in range(1, size):
        parity ^= (table[:, :j] > table[:, j, None]).sum(axis=1) & 1
    table.setflags(write=False)
    parity.setflags(write=False)
    return table, parity


@lru_cache(maxsize=4)
def _book(n):
    """Public position codes, built lazily for approximate reading only."""
    sizes, capacity, step, offset, _ = _layout(n)
    count = _size(n)
    if offset + step * (count - 1) > np.iinfo(np.int64).max:
        raise OverflowError("unsupported code width")
    total = (offset + step * np.arange(count, dtype=np.int64)) % capacity
    if n == 13:
        total, mirror = np.divmod(total, 2)
    hi, r2 = np.divmod(total, factorial(sizes[2]) // 2)
    r0, r1 = np.divmod(hi, factorial(sizes[1]))
    result = np.empty((count, n), dtype=np.uint8)
    parity = np.zeros(count, dtype=np.int64)
    for c, (size, rank) in enumerate(zip(sizes, (r0, r1, 2 * r2))):
        values, signs = _permutations(size)
        parity ^= signs[rank]
        if c == 2:
            rank = rank + parity
        result[:, c::3] = 3 * values[rank] + c
    if n == 13:
        flip = mirror == 1
        result[flip] = _reflect(result[flip])
    result.setflags(write=False)
    return result


def _soft(word):
    """Use only after excluding every radius-1 Ulam match."""
    n = len(word)
    rank = np.empty(n, dtype=np.int16)
    idx = np.arange(n, dtype=np.int16)
    rank[word] = idx
    delta = rank[_book(n)]
    delta -= idx
    np.abs(delta, out=delta)
    distances = delta.sum(axis=1, dtype=np.int16) // 2
    groups = [(0, SHORT)] if n < 13 else [(0, SHORT), (SHORT, LONG)]
    choices = []
    for start, count in groups:
        part = distances[start:start + count]
        d = int(part.min())
        hits = np.flatnonzero(part == d)
        ways = _footrule(n)[d] - _intersection(n, d)
        choices.append((count * len(groups) * ways, start + int(hits[0]), len(hits)))
    cost, label, ties = min(choices)
    p = min(1.0, (_size(n) * _ball(n) + cost) / factorial(n))
    if ties > 1 or sum(x[0] == cost for x in choices) > 1:
        return None, p, "ambiguous"
    return label, p, "approximate"


def _read(word, alpha, soft):
    n = len(word)
    label, mode = _hard(word)
    if label is None:
        if not soft:
            return WideHit(False, None, None, 1.0, "outside", None, None, "outside")
        label, p, mode = _soft(word)
        if label is None:
            return WideHit(False, None, None, p, mode, None, None, mode)
    else:
        p = exact_p(n, corrected=mode == "corrected", bits=_parse(label)[1])
    value, bits = _parse(label)
    if p <= alpha:
        return WideHit(True, value, bits, p, mode, value, bits, mode)
    return WideHit(False, None, None, p, "threshold", value, bits, mode)


class WideList:
    """One keyed list encoder and blind reader. Pass raw, unnumbered items.

    ranker=None uses lexicographic ranks. Any optional ranker must be a
    deterministic, finite, item-only scalar. One modified item is corrected
    at 1% for 8 bits on n=10..24 and 16 bits on n=13..24. At 0.1% these
    minima are 11 and 14. Encoding preserves every item verbatim.
    """

    def __init__(self, key: Key, ranker: Ranker | None = None):
        self._positions = {
            n: _rng(key, 0, n).permutation(n).astype(np.int16)
            for n in range(MIN_ITEMS, MAX_ITEMS + 1)
        }
        self.ranker = ranker

    def _order(self, items, *, writing):
        if isinstance(items, (str, bytes)):
            raise ValueError("pass a sequence of individual text items")
        n = len(items)
        _size(n)
        plain = [canonical(x) for x in items]
        if writing and len(set(plain)) != n:
            raise ValueError("encoding needs distinct normalized items")
        if self.ranker is None:
            ordered = sorted(range(n), key=plain.__getitem__)
        else:
            values = [float(self.ranker(x)) for x in items]
            if not all(map(isfinite, values)):
                raise ValueError("nonfinite item score")
            ordered = sorted(range(n), key=lambda i: (values[i], plain[i]))
        return np.asarray(ordered, dtype=np.int16)

    def encode(self, items: Sequence[str], value: int | None = None,
               bits: int | None = None) -> list[str]:
        n = len(items)
        label = _label(value, bits, n)
        ranks = self._order(items, writing=True)
        desired = _code(n, label)
        # Item rank j is sent to the unique position i with tau[i] = desired[j].
        order = ranks[np.argsort(desired)[self._positions[n]]]
        return [items[int(i)] for i in order]

    def decode(self, items: Sequence[str], alpha: float = .01, *,
               soft: bool = True) -> WideHit:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        ranks = self._order(items, writing=False)
        return _read(self._positions[len(items)][ranks], float(alpha), soft)
