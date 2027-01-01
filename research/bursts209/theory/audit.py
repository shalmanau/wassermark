"""Exact list competition for an arbitrary clean P packet at a specified site.

A trial replaces one original symbol with k free symbols, 0 <= k <= 4.
The result describes the full P list before any automatic routing. The
sampling model is uniform on the 32**k possible replacement tuples.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from wassermark.meaning_channel import CHECKS, GROUP_BITS, admissible
from wassermark.meaning_message import pack
from wassermark.meaning_spread import MAX_GROUPS, Layer
from wassermark.word_payload import BinaryBasis

B = GROUP_BITS
Q = 1 << B
GUARD = CHECKS["P"]


def _rank(columns, width):
    mask = (1 << width) - 1
    basis = BinaryBasis()
    for col in columns:
        # Only the rank is needed, so no support masks need to be retained.
        basis.add(col & mask, 0)
        if basis.rank == width:
            break
    return basis.rank


def _columns(layer, start, stop):
    for i in range(start, stop):
        for j in range(B):
            yield layer.column(i, 1 << j)


def control_rank(n):
    layer = Layer(n, B)
    return _rank(_columns(layer, 0, n), layer.r + GUARD)


def _bonus_mass(n):
    """Upper bound conditional on A, B and guard for the frozen S209 frame.

    See the finite-rank checks and the decomposition by prefix in README.md.
    """
    if n < 5:
        return Fraction(0)
    if n < 11:
        return Fraction(1, 2)
    if n < 24:
        language = 256 if n < 20 else 128 if n == 20 else 64
        return Fraction(195 + language, 1024)
    return Fraction(1, 4)


def _suffix_mask(suffix):
    if type(suffix) is not int or suffix not in (0, 2):
        raise ValueError("the two S209 protocols use zero or two suffix bits")
    return (1 << suffix) - 1


def null_bound(m, sizes=(2, 3, 4), *, suffix=0):
    """Union bound at fixed received length for independent uniform symbols.

    Each requested width is tested with the same suffix rule, before routing.
    The k=0 term bounds a word's runs by n. The two-bit bound uses the
    specific alphabet, matrices and canonical frame shipped with S209.
    """
    if type(m) is not int or m < 0:
        raise ValueError("invalid received length")
    _suffix_mask(suffix)
    result = Fraction()
    for k in set(sizes):
        if type(k) is not int or k < 0:
            raise ValueError("invalid burst width")
        n = m + 1 - k
        if not 1 <= n <= MAX_GROUPS:
            continue
        if n * B <= Layer(n, B).r + GUARD:
            continue
        numerator = 1 + n * (Q - 1) if k else n * Q
        weight = _bonus_mass(n) if suffix else 1
        result += weight * Fraction(numerator, 1 << control_rank(n))
    return min(result, Fraction(1))


def raw_dimensions(n, start, k, *, suffix=0):
    """Ranks on a window of k+1 groups, before and after the raw 32 bits.

    The difference is the dimension of payload changes preserving both checks,
    the guard, low format bit and optional suffix for eight lowercase hex digits.
    """
    layer = Layer(n, B)
    prefix = layer.r + GUARD + 1
    if n * B < prefix + 32:
        raise ValueError("raw frame exceeds the group budget")
    if type(k) is not int or type(start) is not int or k < 0 or not 0 <= start < n - k:
        raise ValueError("window outside the packet")
    cols = list(_columns(layer, start, start + k + 1))
    tail = _suffix_mask(suffix)
    control = ((1 << prefix) - 1) | (tail << (prefix + 32))
    width = prefix + 32 + suffix
    return _rank((c & control for c in cols), width), _rank(cols, width)


@dataclass(frozen=True)
class Rival:
    replacement: tuple[int, ...]
    width: int
    start: int
    message: str


@dataclass(frozen=True)
class Audit:
    message: str
    total: int
    competing: int
    by_width: tuple[tuple[int, int], ...]
    example: Rival | None

    @property
    def unique(self):
        return Fraction(self.total - self.competing, self.total)


def _restorations(y, h, layer):
    """All windows with the first parity fixed, including failing second checks."""
    col = layer.column
    v = layer.offset
    for j in range(1, layer.n):
        v ^= col(j, y[j + h - 1])
    x = v & (Q - 1)
    v ^= col(0, x)
    for i in range(layer.n):
        yield i, v
        if i + 1 < layer.n:
            delta = x ^ y[i]
            x = delta ^ y[i + h]
            v ^= col(i, delta) ^ col(i + 1, delta)


def _solutions(base, columns, width):
    """Enumerate assignments satisfying the two checks and the guard.

    Every retained bit contributes to its observed slot and to the parity
    completion. A pivot tracks input bits as well as the low check vector.
    """
    low = (1 << width) - 1
    pivots = BinaryBasis()
    moves = []

    def effect(mask):
        v = 0
        for bit, col in columns:
            if mask & (1 << bit):
                v ^= col
        return v

    for j, col in columns:
        residue, mask = pivots.reduce(col & low)
        if residue:
            pivots.add(col & low, j)
        else:
            mask ^= 1 << j
            moves.append((mask, effect(mask)))
    residue, point = pivots.reduce(base & low)
    if residue:
        return
    value = base ^ effect(point)
    yield point, value >> width
    for step in range(1, 1 << len(moves)):
        flip, delta = moves[(step & -step).bit_length() - 1]
        point ^= flip
        value ^= delta
        yield point, value >> width


def _rivals(y, site, k, h, packet, payload, tail):
    """Yield disjoint assignments within one window, with a possible free interval."""
    n = len(y) + 1 - h
    if not 1 <= n <= MAX_GROUPS:
        return
    layer = Layer(n, B)
    width = layer.r + GUARD
    if n * B <= width:
        return
    number, bits = payload
    mask = (1 << bits) - 1
    for i, base in _restorations(y, h, layer):
        if i == site and h == k:
            continue
        # The overlap of [site, site+k) and [i, i+h) vanishes entirely.
        lo = min(k, max(0, i - site))
        hi = min(k, max(0, i + h - site))
        cols = []
        for r in range(k):
            if lo <= r < hi:
                continue
            t = site + r
            slot = t if t < i else t - h + 1
            for j in range(B):
                delta = layer.column(i, 1 << j) ^ layer.column(slot, 1 << j)
                cols.append((r * B + j, delta))
        for point, data in _solutions(base, cols, width):
            if data & mask == number:
                continue
            other = admissible(data, n, GUARD)
            if other is None or other == packet:
                continue
            if tail and (data >> pack(other)[1]) & tail:
                continue
            yield i, other, point, lo, hi


def audit(symbols, site, k, *, sizes=(0, 1, 2, 3, 4), suffix=0):
    """Count tuples admitting another decoded message at any requested width.

    At most 32**4 entries are needed for one width. Union over the other
    windows and lengths is exact, with no independence assumption. Zero
    competing tuples certifies uniqueness in the requested P list.
    Use sizes=(2, 3, 4), suffix=2 for the extra list in the second protocol.
    The older priority branches are outside that list.
    """
    seq = tuple(symbols)
    if any(type(x) is not int or not 0 <= x < Q for x in seq):
        raise ValueError("invalid group symbol")
    if type(site) is not int or not 0 <= site < len(seq):
        raise ValueError("invalid replacement site")
    sizes = tuple(sizes)
    widths = (k, *sizes)
    if k not in sizes or any(type(h) is not int or h not in range(5) for h in widths):
        raise ValueError("use widths from 0 to 4, including the actual width")
    layer = Layer(len(seq), B)
    width = layer.r + GUARD
    v = layer.value(seq)
    msg = admissible(v >> width, len(seq), GUARD)
    if v % (1 << width) or msg is None:
        raise ValueError("expected a clean canonical P centre")
    payload = pack(msg)
    tail = _suffix_mask(suffix)
    if v >> (width + payload[1]) & tail:
        raise ValueError("the packet does not satisfy the requested suffix")
    y = seq[:site] + (0,) * k + seq[site + 1 :]
    total = Q**k
    seen = 0
    by_width = []
    example = None
    for h in sorted(set(sizes)):
        marked = bytearray(total)
        for i, other, point, lo, hi in _rivals(y, site, k, h, msg, payload, tail):
            if example is None:
                repl = tuple((point >> (B * r)) & (Q - 1) for r in range(k))
                example = Rival(repl, h, i, other)
            if lo == hi:
                marked[point] = 1
            else:
                stride = Q**lo
                marked[point : point + Q**hi : stride] = b"\1" * Q ** (hi - lo)
        by_width.append((h, marked.count(1)))
        seen |= int.from_bytes(marked, "little")
    return Audit(msg, total, seen.bit_count(), tuple(by_width), example)
