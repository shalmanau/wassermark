"""Blind binary payloads with sender-only restrictions and one-edit recovery.

A position is a bit supplied by the caller. A word edit is covered only if it
causes at most one bit substitution, insertion or deletion. The cost of each
change is private to the sender. The statistical test assumes an independent
uniform shift, modelled here by domain-separated keyed hashing. This provides
neither secrecy nor authentication. See research/meaning_code/.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import hashlib
import math
import struct
from typing import Iterable

from .word_payload import BinaryBasis, _indices


def _bytes(data: str | bytes) -> bytes:
    if isinstance(data, str):
        return data.encode("utf-8")
    if not isinstance(data, bytes):
        raise TypeError("expected str or bytes")
    return data


def _gamma(n):
    """Elias gamma, reading low bits first, including the low-order suffix."""
    z = n.bit_length() - 1
    return ((n ^ (1 << z)) * 2 + 1) << z, 2 * z + 1


def _raw_header(size):
    if size in (1, 2):
        return 2 * size - 1, 2
    if 3 <= size <= 5:
        return (size + 9) << 1, 5
    code, length = _gamma(size - 5)
    return (code << 5) | 30, length + 5


def _compact(raw):
    """Encode the union of ASCII and U+0400..U+047F as a byte alphabet."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if text.isascii():
        return None
    out = bytearray()
    for c in map(ord, text):
        if c < 128:
            out.append(c)
        elif 0x400 <= c < 0x480:
            out.append(c - 0x400 + 128)
        else:
            return None
    return out


def serialize(data: str | bytes) -> tuple[int, int]:
    """Return a prefix-free (value, bit count), transmitted low bits first.

    Empty data, a single decimal digit, and short byte counts have compact
    prefixes. All byte strings, including non-UTF-8 data, are representable.
    """
    raw = _bytes(data)
    if not raw:
        return 20, 5
    if len(raw) == 1 and raw.isdigit():
        return int(raw) << 1, 5
    prefix, width = _raw_header(len(raw))
    packed = _compact(raw)
    if packed is not None:
        code, length = _gamma(len(packed))
        if length + 5 + len(packed) * 8 < width + len(raw) * 8:
            prefix, width, raw = (code << 5) | 22, length + 5, packed
    return (int.from_bytes(raw, "little") << width) | prefix, width + 8 * len(raw)


def serialized_width(size: int | str | bytes) -> int:
    """Exact width for data, worst-case width for a byte count."""
    if type(size) is int:
        if size < 0:
            raise ValueError("negative byte count")
        return _raw_header(size)[1] + 8 * size if size else 5
    return serialize(size)[1]


def _frame(value, width):
    """Read only the prefix. Returns header bits, stored bytes, compact flag."""
    if value & 1:
        return 2, 1 + ((value >> 1) & 1), False
    if width < 5:
        return None
    tag = (value >> 1) & 15
    if tag <= 10:
        return 5, 0, False
    if 12 <= tag <= 14:
        return 5, tag - 9, False
    v = value >> 5
    z = (v & -v).bit_length() - 1
    if z < 0 or 6 + 2 * z > width:
        return None
    size = (1 << z) | ((v >> (z + 1)) & ((1 << z) - 1))
    return 6 + 2 * z, size if tag == 11 else size + 5, tag == 11


def deserialize(value: int, width: int) -> bytes | None:
    """Parse one low-order prefix. Ignore spare high bits. Reject truncation."""
    if (type(value) is not int or type(width) is not int or value < 0
            or width < 0 or value.bit_length() > width):
        raise ValueError("invalid bit string")
    frame = _frame(value, width)
    if frame is None:
        return None
    header, size, compact = frame
    used = header + 8 * size
    if used > width:
        return None
    word = value & ((1 << used) - 1)
    if not size:
        return b"" if word == 20 else bytes([48 + (word >> 1)])
    body = (word >> header).to_bytes(size, "little")
    if compact:
        body = "".join(chr(c if c < 128 else c + 0x400 - 128) for c in body).encode()
    # Do not accept longer alternate encodings of the same data.
    return body if serialize(body) == (word, used) else None


@dataclass(frozen=True)
class Written:
    bits: tuple[int, ...]
    changed: tuple[int, ...]
    cost: float
    rank: int
    required: int
    attempts: int


@dataclass(frozen=True)
class Read:
    detected: bool
    data: bytes | None
    p: float
    reason: str

    @property
    def corrected(self):
        return self.detected and self.reason != "clean"

    @property
    def utf8(self):
        if self.data is None:
            return None
        try:
            return self.data.decode("utf-8")
        except UnicodeDecodeError:
            return None


def _bits(seq):
    seq = tuple(seq)
    if any(bit not in (0, 1) or not isinstance(bit, int) for bit in seq):
        raise ValueError("a binary sequence is required")
    return tuple(map(int, seq))


def _weights(costs):
    weights = tuple(math.inf if c is None else float(c) for c in costs)
    if any(math.isnan(c) or c < 0 for c in weights):
        raise ValueError("change costs must be nonnegative or None")
    return weights


def _xor(bits, rows, shift):
    for bit, row in zip(bits, rows):
        if bit:
            shift ^= row
    return shift


def _guard(n, denominator, correct, sync):
    # Cover all hypotheses for an observation, even across a length boundary.
    volume = (n + 1 if correct else 1) * (3 if sync else 1)
    bound = (denominator * volume - 1).bit_length()
    return max(bound, 2 * n.bit_length() + 2) if sync else bound


def _labels(seed, n, h):
    """Sample distinct nonzero h-bit labels. Only injectivity is required."""
    if not h:
        return (0,) * n
    pool = list(range(1, 1 << h))
    draws = hashlib.shake_256(seed + b"L").digest(8 * n)
    for i, (draw,) in enumerate(struct.iter_unpack("<Q", draws)):
        j = i + draw % (len(pool) - i)
        pool[i], pool[j] = pool[j], pool[i]
    return pool[:n]


class _Layout:
    """Cache only the short projection. Larger payloads extend its columns."""
    def __init__(self, domain, denominator, correct, sync, n):
        self.n = n
        self.g = _guard(n, denominator, correct, sync)
        h = n.bit_length() if correct else 0
        self.width = h + 64
        seed = domain + n.to_bytes(8, "little")
        self._seed = seed
        labels = _labels(seed, n, h)
        tails = hashlib.shake_256(seed + b"C").digest(8 * n)
        self.rows = tuple((tail << h) | label for (tail,), label in
                          zip(struct.iter_unpack("<Q", tails), labels, strict=True))
        self.shift = self._shift(self.width)
        mask = (1 << self.g) - 1
        self.check = tuple(row & mask for row in self.rows)
        self.start = self.shift & mask
        self.inverse = {c: i for i, c in enumerate(self.check)} if correct else {}

    def _shift(self, width):
        draw = hashlib.shake_256(self._seed + b"U").digest((width + 7) // 8)
        return int.from_bytes(draw, "little") & ((1 << width) - 1)

    def project(self, width):
        mask = (1 << width) - 1
        if width <= self.width:
            return tuple(row & mask for row in self.rows), self.shift & mask
        size = (width - self.width + 7) // 8
        stream = hashlib.shake_256(self._seed + b"X")

        def extend(i, row):
            h = stream.copy()
            h.update(i.to_bytes(8, "little"))
            return row | ((int.from_bytes(h.digest(size), "little") << self.width) & mask)

        return tuple(extend(i, c) for i, c in enumerate(self.rows)), self._shift(width)

    def payload(self, bits):
        # A fitting gamma prefix uses at most 2*bit_length(n)+1 bits.
        needed = min(self.n, self.g + 6 + 2 * self.n.bit_length())
        if needed <= self.width:
            rows, shift = self.rows, self.shift
            available = min(self.width, self.n)
        else:
            rows, shift = self.project(needed)
            available = needed
        raw = (_xor(bits, rows, shift) & ((1 << available) - 1)) >> self.g
        frame = _frame(raw, available - self.g)
        if frame is None:
            return None
        total = self.g + frame[0] + 8 * frame[1]
        if total > self.n:
            return None
        if total > available:
            rows, shift = self.project(total)
            raw = _xor(bits, rows, shift) >> self.g
            available = total
        return deserialize(raw, available - self.g)


def _indels(x, target):
    """Yield the guard residual and edit for every distinct one-bit realignment."""
    rows = target.check
    m = len(x)
    if target.n > m:
        # Insert a zero at the end, then move the gap left one step at a time.
        delta = _xor(x, rows, target.start)
        for i in range(m, -1, -1):
            if i == m or x[i]:
                yield delta, i, 0
            if i == m or not x[i]:
                yield delta ^ rows[i], i, 1
            if i and x[i - 1]:
                delta ^= rows[i - 1] ^ rows[i]
    else:
        delta = _xor(x, rows, target.start)
        for i in range(m - 1, -1, -1):
            if i == m - 1 or x[i] != x[i + 1]:
                yield delta, i, None
            if i and x[i] != x[i - 1]:
                delta ^= rows[i - 1]


def _shift_conflict(x, rows):
    """Delete i and insert a bit at j>i. Skip the identity within a run."""
    earlier = set()
    delta = 0
    for j in range(1, len(x)):
        if x[j - 1] != x[j]:
            earlier.add(delta)
            delta ^= rows[j - 1]
        if delta in earlier or (delta ^ rows[j]) in earlier:
            return True
    return False


def _two_more(x, target):
    """Does inserting two bits lead to a zero guard at length n+2?"""
    rows = target.check
    first = set()
    left = 0
    right = _xor(x, rows[2:], target.start)
    for i in range(len(x) + 1):
        first.add(left)
        first.add(left ^ rows[i])
        if right in first or (right ^ rows[i + 1]) in first:
            return True
        if i < len(x) and x[i]:
            left ^= rows[i] ^ rows[i + 1]
            right ^= rows[i + 1] ^ rows[i + 2]
    return False


def _two_less(x, target):
    """Does deleting two bits lead to a zero guard at length n-2?"""
    first = set()
    left = 0
    right = _xor(x[2:], target.check, target.start)
    for i, row in enumerate(target.check):
        first.add(left)
        if right in first:
            return True
        if x[i] != x[i + 1]:
            left ^= row
        if x[i + 1] != x[i + 2]:
            right ^= row
    first.add(left)
    return right in first


def _candidates(mask, moves, weights):
    """Exact small cosets, otherwise a bounded cost-ordered beam."""
    active = {w for w in weights if math.isfinite(w)}
    uniform = next(iter(active)) if len(active) == 1 else None

    def score(x):
        count = x.bit_count()
        cost = (uniform * count if uniform is not None
                else math.fsum(weights[i] for i in _indices(x)))
        return cost, count, x

    if len(moves) <= 10:
        points = [mask]
        for move in moves:
            points += [x ^ move for x in points]
        return sorted(map(score, points))
    moves = moves[:128]
    width = max(8, min(64, 1536 // len(moves)))
    beam = [score(mask)]
    for move in moves:
        more = [score(x ^ move) for _, _, x in beam]
        beam = sorted(beam + more)[:width]
    return beam


class MeaningCode:
    """Preselect one profile at both ends. Never select by trying a reader.

    The default corrects one substitution, insertion or deletion. Set
    sync=False to protect substitutions alone. Set both sync and correct
    to False to trade correction for a shorter guard.
    """
    def __init__(self, key: bytes, *, alpha=.001, sync=True, correct=True):
        if not isinstance(key, bytes) or not 16 <= len(key) <= 64:
            raise ValueError("expected 16 to 64 key bytes")
        if type(sync) is not bool or type(correct) is not bool or sync and not correct:
            raise ValueError("sync and correct must be bool, sync needs correction")
        if alpha not in (.001, .01):
            raise ValueError("choose alpha=.001 or alpha=.01")
        self.alpha, self.sync, self.correct = alpha, sync, correct
        self._denominator = 1000 if alpha == .001 else 100
        config = bytes((correct, sync, alpha == .001))
        domain = hashlib.blake2b(config, key=key, person=b"wm.mean.v1",
                                 digest_size=32).digest()
        self._layout = lru_cache(maxsize=5)(
            partial(_Layout, domain, self._denominator, correct, sync))

    def _guard(self, n):
        return _guard(n, self._denominator, self.correct, self.sync)

    def required(self, n: int, size: int | str | bytes) -> int:
        """Number of linear constraints, including protection and framing."""
        if type(n) is not int or n < 0:
            raise ValueError("invalid number of positions")
        return self._guard(n) + serialized_width(size)

    def rank(self, costs: Iterable[float | None], size: int | str | bytes) -> int:
        """Sender's rank before certification. Returns zero for disabled lengths."""
        weights = _weights(costs)
        n = len(weights)
        d = self.required(n, size)
        if d > n:
            return 0
        columns, _ = self._layout(n).project(d)
        base = BinaryBasis()
        for i, weight in enumerate(weights):
            if math.isfinite(weight):
                base.add(columns[i], i)
                if base.rank == d:
                    break
        return base.rank

    def _lengths(self, m):
        ns = (m, m + 1, m - 1) if self.sync else (m,)
        return tuple(n for n in ns if n >= 5 and n >= self._guard(n) + 5)

    def false_alarm(self, m: int) -> float:
        """Union bound at the observed length, under the independent-shift null."""
        if type(m) is not int or m < 0:
            raise ValueError("invalid number of positions")
        return sum((n + 1 if self.correct else 1) / (1 << self._guard(n))
                   for n in self._lengths(m))

    def _centers(self, bits):
        for n in self._lengths(len(bits)):
            layout = self._layout(n)
            if n == len(bits):
                delta = _xor(bits, layout.check, layout.start)
                if not delta:
                    yield bits, "clean"
                elif delta in layout.inverse:
                    i = layout.inverse[delta]
                    yield bits[:i] + (1 - bits[i],) + bits[i + 1:], "substitution"
            else:
                for delta, i, bit in _indels(bits, layout):
                    if not delta:
                        if bit is None:
                            yield bits[:i] + bits[i + 1:], "insertion"
                        else:
                            yield bits[:i] + (bit,) + bits[i:], "deletion"

    def decode(self, bits: Iterable[int]) -> Read:
        """Read a single payload blind. The reason names the observed error."""
        seq = _bits(bits)
        centers = self._centers(seq)
        hit = next(centers, None)
        if hit is None:
            reason = "outside" if self._lengths(len(seq)) else "short"
            return Read(False, None, 1., reason)
        if next(centers, None) is not None:
            return Read(False, None, 1., "ambiguous")
        point, reason = hit
        data = self._layout(len(point)).payload(point)
        if data is None:
            return Read(False, None, 1., "frame")
        return Read(True, data, self.false_alarm(len(seq)), reason)

    def _isolated(self, x):
        """For a known center, exclude every other guard center within two edits."""
        n = len(x)
        rows = self._layout(n).check
        # The nonzero, distinct check columns already exclude 1-2 substitutions.
        if _shift_conflict(x, rows) or _shift_conflict(x[::-1], rows[::-1]):
            return False
        for size in (n - 1, n + 1):
            if size < self._guard(size) + 5:
                continue
            target = self._layout(size)
            if any(not delta or delta in target.inverse for delta, _, _ in _indels(x, target)):
                return False
        if n - 2 >= self._guard(n - 2) + 5 and _two_less(x, self._layout(n - 2)):
            return False
        if n + 2 >= self._guard(n + 2) + 5 and _two_more(x, self._layout(n + 2)):
            return False
        return True

    def certify(self, bits: Iterable[int]) -> bool:
        """Check that the unedited sequence is a valid, isolated frame center."""
        seq = _bits(bits)
        n = len(seq)
        if n < self._guard(n) + 5:
            return False
        layout = self._layout(n)
        if _xor(seq, layout.check, layout.start) or layout.payload(seq) is None:
            return False
        return not self.sync or self._isolated(seq)

    def encode(self, bits: Iterable[int], costs: Iterable[float | None],
               data: str | bytes, *, optimize=True) -> Written | None:
        """Return a self-checked writing or None if no admissible path was found.

        cost[i] is the price of toggling bit i. None and +inf lock positions.
        With optimize=False only the initial cost-ordered basis is tried.
        A full rank guarantees the linear system, not the sync certificate.
        """
        seq, weights, raw = _bits(bits), _weights(costs), _bytes(data)
        n = len(seq)
        if len(weights) != n:
            raise ValueError("one cost per bit is required")
        frame, width = serialize(raw)
        g = self._guard(n)
        d = g + width
        if d > n:
            return None
        layout = self._layout(n)
        rows, shift = layout.project(d)
        base = BinaryBasis()
        moves = []
        order = sorted((i for i in range(n) if math.isfinite(weights[i])),
                       key=weights.__getitem__)
        for i in order:
            rest, selected = base.reduce(rows[i])
            if rest:
                base.add(rows[i], i)
            elif optimize:
                moves.append(selected ^ (1 << i))
            if base.rank == d and (not optimize or len(moves) >= 128):
                break
        rest, mask = base.reduce(_xor(seq, rows, shift) ^ (frame << g))
        if rest:
            return None
        for attempt, (cost, _, choices) in enumerate(_candidates(mask, moves, weights), 1):
            written = list(seq)
            changed = tuple(sorted(_indices(choices)))
            for i in changed:
                written[i] ^= 1
            point = tuple(written)
            if self.sync and not self._isolated(point):
                continue
            check = self.decode(point)
            if not check.detected or check.data != raw or check.corrected:
                raise ArithmeticError("inconsistent payload or certificate")
            return Written(point, changed, cost, base.rank, d, attempt)
        return None
