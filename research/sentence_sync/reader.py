"""S9b: blind synchronization under one sentence insertion or deletion.

The code depends on the packed RS table used by the S9 reader. See THEORY.md.
It is an experimental reader. Do not select among profiles after reading.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import chain
from math import comb
from operator import xor

from wassermark.sentence_payload import SentencePayload, segments
from wassermark.word_payload import BinaryBasis, Read, Written, _indices
from wassermark.wordcode import MIN_WORDS, words

GROUPS = {1: 17, 2: 20}
NO_DECISION, CONFLICT = -1, -2


def volume(g, t):
    return sum(comb(g, j)*31**j for j in range(t+1))


def gaps(g, t):
    """Bound the union for one missing symbol, not knowing its position."""
    common = 1 if t == 1 else 1024 + 31*(g-2)
    return 32*g*volume(g-1, t-1) - (g-1)*common


def budget(m, cap, t, known=None):
    """Number of raw-observation offsets per center, possibly an upper bound."""
    if m <= 0:
        return 0
    g, h = min(m, cap), min(m+1, cap)
    if known is not None:
        if m == known:
            return volume(g, t)
        if m == known-1:
            return gaps(h, t)
        if m == known+1:
            return m*volume(min(m-1, cap), t-1)
        return 0
    # Even unavailable hypotheses may be included in this upper bound.
    ordinary = volume(g, t)
    common = volume(g, t-1) if m < cap else 32*volume(g-1, t-1)
    dropped = gaps(h, t) - common
    extra = (g-1)*volume(min(m-1, cap), t-1)
    return ordinary + dropped + extra


class _Columns(SentencePayload):
    """Keep S9's writer and fields, optionally extend the binary tail."""

    def __init__(self, key, *, alpha, protection, family):
        super().__init__(key, alpha=alpha, protection=protection)
        self.groups = GROUPS[self.t] if family == "grouped" else 32
        if family == "wider":
            self.short += self.t
            self.long += self.t
            if self.long > 48:
                raise ValueError("not enough bits in the independent offset")
            self._offset = int.from_bytes(key[32:], "little") % (1 << self.long)
            self._columns = tuple(
                self._extend_row(i, tuple(x & self.tag for x in row))
                for i, row in enumerate(self._columns)
            )
            self._mass = tuple(v / (1 << self.t) for v in self._mass)

    def column(self, i, z):
        return super().column(min(i, self.groups-1), z)


def perturbations(seq):
    """Every possible received string after at most one segment edit.

    Equal neighbors may cause repetitions. All changes of words within one
    segment are covered by changing its symbol to any one of the 32 values.
    """
    yield seq
    for j in range(len(seq)+1):
        a, b = seq[:j], seq[j:]
        for z in range(32):
            yield a + (z,) + b
        if b:
            yield a + b[1:]
            for z in range(32):
                if z != b[0]:
                    yield a + (z,) + b[1:]


def mixtures(directions, q):
    """31 fixed uniform linear combinations of free directions, including repeats."""
    import numpy as np

    k = len(directions)
    rng = np.random.default_rng([541211, q, k])
    return [reduce(xor, (x for x,c in zip(directions,row,strict=True) if c), 0)
            for row in rng.integers(2, size=(31,k), dtype=np.uint8)]


@dataclass(frozen=True)
class Certificate:
    written: Written | None
    attempts: int
    candidates: int
    observations: int
    reason: str


class Sync:
    """One reader. 'known' assumes exactly 21 original sentences by design."""

    def __init__(self, key: bytes, *, alpha=.001, protection="one", family="grouped"):
        if family not in ("grouped", "wider", "known"):
            raise ValueError("unknown synchronization rule")
        self.family = family
        self.base = _Columns(key, alpha=alpha, protection=protection, family=family)
        self.known = 21 if family == "known" else None
        r = self.base
        self.cap, self.t = r.groups, r.t
        self.atom = 257 / 2**r.short + 65536 / 2**r.long
        # The count budget is constant once m >= cap + 1 in the grouped map.
        self.false_alarm = self.atom * max(
            budget(m, self.cap, self.t, self.known) for m in range(1, self.cap+2)
        )
        if self.false_alarm > alpha:
            raise ArithmeticError("synchronization exceeds the declared level")
        self._tag = r.tag
        self._repair = r._repair
        self._cols = r._columns
        self._valid = lru_cache(maxsize=35)(self._rank_safe)
        self._mass = lru_cache(maxsize=40)(self._fee)
        self._header, self._short_mask = r.header, (1 << (r.short-r.header))-1

    def _rank_safe(self, n):
        """At most the last class can have two or more representatives."""
        g, width = min(n, self.cap), self.base.long
        if (g-1)*5 < width:
            return False
        for omit in range(g-int(n > self.cap)):
            basis = BinaryBasis()
            for i in range(g):
                if i != omit:
                    for b in range(5):
                        basis.add(self._cols[i][1 << b], 5*i+b)
                if basis.rank == width:
                    break
            if basis.rank != width:
                return False
        return True

    def admissible(self, n):
        if self.known is not None and n != self.known:
            return False
        return n > 0 and self._valid(min(n, self.cap+1))

    def hypotheses(self, m):
        return self.admissible(m), self.admissible(m+1), self.admissible(m-1)

    def _fee(self, m):
        return self.atom * budget(m, self.cap, self.t, self.known)

    def _label(self, shifted, g, limit, hole=-1):
        """Packed label of a valid correction, or NO_DECISION.

        If a gap is present, allow one extra error but only at the gap.
        The packed positions in S9 are in descending order.
        """
        tag = shifted & self._tag
        packed = self._repair[tag]
        if packed:
            if packed < 1024:
                i = packed >> 5
                if i >= g or (not limit and i != hole):
                    return NO_DECISION
                shifted ^= self._cols[i][packed & 31]
            else:
                i, j = packed >> 15, (packed >> 5) & 31
                if i >= g or (limit < 2 and hole != i and hole != j):
                    return NO_DECISION
                shifted ^= self._cols[i][(packed >> 10) & 31] ^ self._cols[j][packed & 31]
        elif tag:
            return NO_DECISION
        label = shifted >> self._header
        if label & 1:
            return label if label < 1 << 17 else NO_DECISION
        label &= self._short_mask
        return label if label <= 512 else NO_DECISION

    def _scan(self, seq, allowed, offset):
        """Examine all alignments in O(m); early exit on competing labels."""
        m, cap = len(seq), self.cap
        same, lost, added = allowed
        if not (same or lost or added) or not m:
            return NO_DECISION
        cols, label, t = self._cols, self._label, self.t
        start = offset
        for j, z in enumerate(seq):
            start ^= cols[min(j, cap-1)][z]
        found = label(start, min(m, cap), t) if same else NO_DECISION
        if lost:
            # First append a zero. A gap moved through a run of slots with
            # equal column value never changes the hypothetical observation.
            v = start
            h = min(m+1, cap)
            for k in range(h-1, -1, -1):
                if k < h-1:
                    z = seq[k]
                    v ^= cols[k][z] ^ cols[k+1][z]
                if same and m >= cap and k == cap-1:
                    continue  # entirely covered by same
                hit = label(v, h, t-1, k)
                if hit != NO_DECISION:
                    if found >= 0 and hit != found:
                        return CONFLICT
                    found = hit
        if added:
            g = min(m-1, cap)
            # If same is active, removing a suffix item from the final run
            # is already covered by a substitution and t-1 other edits.
            j0 = min(m, cap)-2 if same else m-1
            if j0 >= 0:
                v = start ^ cols[min(m-1, cap-1)][seq[-1]]
                if same:
                    # Move the omitted slot to j0+1 inside the final run.
                    v ^= cols[j0+1][seq[-1]] ^ cols[j0+1][seq[j0+1]]
                for j in range(j0, -1, -1):
                    if same or j < j0:
                        row = cols[min(j, cap-1)]
                        v ^= row[seq[j]] ^ row[seq[j+1]]
                    hit = label(v, g, t-1)
                    if hit != NO_DECISION:
                        if found >= 0 and hit != found:
                            return CONFLICT
                        found = hit
        return found

    def read(self, seq):
        seq = tuple(seq)
        if any(type(z) is not int or z < 0 or z > 31 for z in seq):
            raise ValueError("expected integer symbols from 0 to 31")
        m = len(seq)
        allowed = self.hypotheses(m)
        if not m or not any(allowed):
            return Read(False, None, 0, 1., None, "rank_or_length")
        state = self._scan(seq, allowed, self.base._offset)
        if state < 0:
            reason = "ambiguous" if state == CONFLICT else "outside"
            return Read(False, None, 0, 1., None, reason)
        p = self._mass(m)
        # Multiple alignments of the same label need not have equal distances.
        if state & 1:
            return Read(True, state >> 1, 16, p, None, "payload")
        if state:
            return Read(True, (state >> 1)-1, 8, p, None, "payload")
        return Read(True, None, 0, p, None, "presence")

    def decode(self, text):
        blocks = segments(text)
        if sum(map(len, blocks)) < MIN_WORDS:
            return Read(False, None, 0, 1., None, "short")
        if not any(self.hypotheses(len(blocks))):
            return Read(False, None, 0, 1., None, "rank_or_length")
        return self.read(reduce(xor, map(self.base._color, block), 0) for block in blocks)

    def encode(self, rows, value=None, *, bits=None):
        """Ordinary writer. Multiple candidate messages may cause abstention."""
        if not self.admissible(len(rows)):
            return None
        out = self.base.prepare(rows).encode(value, bits=bits)
        if out is not None and len(segments(out.text)) != len(rows):
            raise ArithmeticError("rendering changed the sentence count")
        return out

    def _certifies(self, seq, bits, value):
        target = 0 if not bits else (1 + value) << 1 if bits == 8 else 1 + (value << 1)
        checks = 0
        allowed = {m: self.hypotheses(m) for m in range(len(seq)-1, len(seq)+2)}
        for observed in perturbations(seq):
            checks += 1
            if self._scan(observed, allowed[len(observed)], self.base._offset) != target:
                return False, checks
        return True, checks

    def certify(self, rows, value=None, *, bits=None, limit=32, mixed=False):
        """Describe a single proof-carrying selection, or explicit refusal.

        All selected messages still use the same receive rule. No payload,
        original length, or certificate is needed by the reader.
        """
        if self.t != 1 or type(limit) is not int or not 1 <= limit <= 32:
            raise ValueError("certification supports t=1 and 1 to 32 trials")
        if not self.admissible(len(rows)):
            return Certificate(None, 0, 0, 0, "rank_or_length")
        if bits is None:
            bits = 0 if value is None else (8 if value < 256 else 16)
        p = self.base.prepare(rows)
        mask = p.solve(value, bits=bits)
        if mask is None:
            return Certificate(None, 0, 0, 0, "unreachable")
        width = self.base.long if bits == 16 else self.base.short
        basis = p.bases[width]
        def cost(x):
            return sum(p.parts[j].cost for j in _indices(x))

        independent = BinaryBasis()
        directions = []
        for j, column in enumerate(p.columns):
            remainder, used = basis.reduce(column & ((1 << width)-1))
            if remainder:
                raise ArithmeticError("column outside its own span")
            kernel = used ^ (1 << j)
            if kernel and independent.add(kernel, j):
                directions.append(kernel)
        if mixed:
            directions = mixtures(directions, 16 if bits == 16 else 9)
        choices = [(cost(mask ^ u), i, mask ^ u) for i,u in enumerate(directions)]
        total = 0
        attempts = 0
        for attempt in chain([mask], (x[-1] for x in sorted(choices)[:limit-1])):
            attempts += 1
            text = p.render(attempt)
            counts = list(map(len, segments(text)))
            if len(counts) != len(rows):
                raise ArithmeticError("rendering changed the sentence count")
            if sum(counts) - max(counts) < MIN_WORDS:
                continue
            seq = self.base.symbols(text)
            valid, checked = self._certifies(seq, bits, value)
            total += checked
            if valid:
                out = Written(text, p.rank(bits), width, tuple(_indices(attempt)), cost(attempt))
                return Certificate(out, attempts, 1+len(choices), total, "certified")
        return Certificate(None, attempts, 1+len(choices), total, "no_certificate")
