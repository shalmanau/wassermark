"""One optional, statistically budgeted extension of the legacy A/B reader.

Legacy A has absolute priority. A new protected packet is released only
after ruling out every different legacy A read under a single group change.
An unrelated compact B read can still occur and is exposed as ambiguity.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from heapq import nsmallest
from itertools import combinations
from typing import Literal

from . import meaning_short_repair as short
from . import meaning_text as old
from .meaning_frame import _EN, _RU
from .meaning_select import select
from .word_payload import BinaryBasis, _indices

_LOWER = frozenset(_EN + _RU)


@dataclass(frozen=True)
class Reading:
    status: Literal["empty", "ok", "ambiguous"]
    records: tuple[old.Decoded, ...] = ()

    @property
    def messages(self):
        return tuple(x.message for x in self.records)

    @property
    def message(self):
        return self.records[0].message if self.status == "ok" else None


@dataclass(frozen=True)
class Budget:
    check: int
    suffix: int

    def spare(self, text):
        return text in _LOWER

    def tail(self, text):
        return 0 if self.spare(text) else self.suffix


@lru_cache(maxsize=256)
def budget(n: int) -> Budget | None:
    """Reserve enough probability for all legacy single-group corrections."""
    if type(n) is not int or not 0 <= n < (1 << 32):
        raise ValueError("invalid number of groups")
    if n < 64:
        return None
    h0 = (old.MASK*n).bit_length()
    units = 1 << h0
    rest = units - old.MASK*n - 1
    lower = len(_LOWER)
    for h in range(n.bit_length(), h0-4):
        # Multiply all measures by 256, the size of the lower-case prefix space.
        after_letters = (rest << (8+h)) - 2*lower*(n+1)*units
        if after_letters > 0:
            needed = (256-lower)*(n+1)*units
            tail = ((needed-1)//after_letters).bit_length()
            return Budget(old.CHECK+h, tail)
    return None


class _Extra(short._Profile):
    def __init__(self, p, key, limits):
        super().__init__(p, key, "long4")
        self.check = limits.check
        self.limits = limits
        assert self.label_bits < self.check

    def read(self):
        value, corrected = self._repair(self.value())
        if value is None or value & ((1 << (self.check-1))-1):
            return None
        frame = value >> self.check
        message = old.deserialize(frame, old.WIDTH-self.check)
        if not message or not old.valid_message(message):
            return None
        spare = self.limits.spare(message)
        tail = self.limits.tail(message)
        _, width = old.serialize(message)
        if (value & ((1 << (self.check-spare))-1)
                or self.check+width+tail > old.WIDTH
                or self.check+width+tail-spare > self.n
                or (frame >> width) & ((1 << tail)-1)):
            return None
        return old.Decoded(message, True, corrected)

    def problem(self, edits, message):
        frame, width = old.serialize(message)
        spare = self.limits.spare(message)
        total = self.check + width + self.limits.tail(message)
        if total > old.WIDTH or total-spare > self.n:
            return None
        choices, variants = old._options(self.p, self, edits, total)
        target = ((frame << self.check) ^ self.value()) & ((1 << total)-1)
        if spare:
            target = short._drop(target, self.check-1)
            deltas = [short._drop(c.delta, self.check-1) for c in choices]
        else:
            deltas = [c.delta for c in choices]
        return variants, deltas, target, total-spare


def _resolve(first, extra, compact):
    if first is not None:
        return Reading("ok", (first,))
    if extra is None:
        return Reading("empty") if compact is None else Reading("ok", (compact,))
    if compact is not None and compact.message != extra.message:
        return Reading("ambiguous", (extra, compact))
    return Reading("ok", (extra,))


def decode(text: str, *, key=old.SEED) -> Reading:
    """A differing legacy compact result is always returned to the caller."""
    p = old._pieces(text)
    if not p.n:
        return Reading("empty")
    first = old._Profile(p, True, key).read()
    if first is not None:
        return Reading("ok", (first,))
    limits = budget(p.n)
    extra = _Extra(p, key, limits).read() if limits else None
    return _resolve(None, extra, old._Profile(p, False, key).read())


def _errors(profile):
    """Every old one-group difference, indexed by its unique check prefix."""
    mask = (1 << profile.check)-1
    result = {0: 0}
    for i in range(profile.n):
        group = [0]
        for j in range(old.BITS):
            bit = profile._symbol(i, 1 << j)
            group.extend([a ^ bit for a in group])
        for delta in group[1:]:
            result[delta & mask] = delta
    assert len(result) == 1+profile.n*old.MASK
    return result


def _certified(profile, errors, message):
    """Can a single damaged group lead legacy A to any different frame?"""
    value = profile.value()
    width = profile.check
    need = value & ((1 << width)-1)
    for label, delta in errors.items():
        other = need ^ label
        if other < label or other not in errors:
            continue
        corrected = value ^ delta ^ errors[other]
        text = old.deserialize(corrected >> width, old.WIDTH-width)
        if (text and text != message and old.valid_message(text)
                and width+old.serialize(text)[1] <= old.BITS*profile.n):
            return False
    return True


def certified(text: str, message: str, *, key=old.SEED) -> bool:
    """Certify the old-A priority property for an actual new protected record."""
    p = old._pieces(text)
    limits = budget(p.n)
    if not limits or _Extra(p, key, limits).read() != old.Decoded(message, True):
        return False
    first = old._Profile(p, True, key)
    return _certified(first, _errors(first), message)


def _solutions(variants, deltas, target, width):
    """Enumerate inexpensive candidates in a binary system of disjoint groups."""
    order = sorted(range(len(deltas)), key=lambda j: (variants[j].cost, j))
    basis = BinaryBasis()
    moves = []
    for i in order:
        residue, previous = basis.reduce(deltas[i])
        if residue:
            basis.add(deltas[i], i)
        else:
            moves.append(previous ^ (1 << i))
    residue, origin = basis.reduce(target)
    if residue:
        return
    if len(moves) <= 12:
        def masks():
            value = origin
            yield value
            for i in range(1, 1 << len(moves)):
                value ^= moves[(i & -i).bit_length()-1]
                yield value
        pool = masks()
    else:
        from .meaning_select import Choice
        cols = [Choice(i, i+1, d, variants[i].cost) for i, d in enumerate(deltas)]
        chosen = select(cols, target, width)
        first = origin if chosen is None else sum(1 << i for i in chosen)
        pool = {origin, first, *(first ^ d for d in moves[:128])}
        pool.update(first ^ a ^ b for a, b in combinations(moves[:32], 2))

    def price(mask):
        return sum(variants[j].cost for j in _indices(mask)), mask.bit_count(), mask

    for mask in nsmallest(32, pool, key=price):
        yield tuple(variants[i] for i in _indices(mask))


def _alternative_packets(profile, edits, chosen):
    """Swap a same-group representative or add a neutral approved replacement."""
    by_group = {profile.delta(e)[0]: e for e in chosen}
    others = {}
    alternatives = []

    def disjoint(e, selected):
        return all(e.end <= x.start or x.end <= e.start for x in selected)

    for e in edits:
        if e in chosen or not (0 <= e.cost < float("inf")):
            continue
        triplet = profile.delta(e)
        if not triplet:
            continue
        i, _, delta = triplet
        if not delta:
            if disjoint(e, chosen):
                alternatives.append((*chosen, e))
        elif i in by_group:
            alternatives.append(tuple(e if x == by_group[i] else x for x in chosen))
        else:
            # Two flips restore the parity because long4 is a word count.
            group = others.setdefault(i, [])
            for previous in group[:8]:
                if disjoint(e, (previous,)):
                    alternatives.append((*chosen, previous, e))
            group.append(e)
    yield from nsmallest(16, alternatives, key=lambda group: sum(x.cost for x in group))


def _packets(profile, edits, variants, deltas, target, width):
    for i, chosen in enumerate(_solutions(variants, deltas, target, width)):
        yield chosen
        if i < 2:
            yield from _alternative_packets(profile, edits, chosen)


def encode_extra(text: str, message: str, edits, *, key=old.SEED) -> old.Encoded | None:
    """Attempt only the additional certified branch. Normally use encode()."""
    if not old.valid_message(message):
        return None
    p = old._pieces(text)
    limits = budget(p.n)
    if limits is None:
        return None
    profile = _Extra(p, key, limits)
    edits = tuple(edits)
    problem = profile.problem(edits, message)
    if problem is None:
        return None
    errors = None
    for chosen in _packets(profile, edits, *problem):
        chosen = tuple(sorted(chosen, key=lambda e: e.start))
        marked = old.apply(text, chosen)
        pieces = old._pieces(marked)
        if pieces.n != p.n:
            continue
        legacy = old._Profile(pieces, True, key)
        if errors is None:
            errors = _errors(legacy)
        if not _certified(legacy, errors, message):
            continue
        if decode(marked, key=key) == Reading("ok", (old.Decoded(message, True),)):
            return old.Encoded(marked, chosen, True, problem[3])
    return None


def encode(text: str, message: str, edits, *, key=old.SEED,
           protect: bool | None = None) -> old.Encoded | None:
    """Preserve old protected output, try the certified extension, then compact."""
    edits = tuple(edits)
    if protect is not False:
        packet = old.encode(text, message, edits, key=key, protect=True)
        if packet is not None:
            return packet
        packet = encode_extra(text, message, edits, key=key)
        if packet is not None or protect is True:
            return packet
    packet = old.encode(text, message, edits, key=key, protect=False)
    if packet is not None and decode(packet.text, key=key) == Reading("ok", (old.Decoded(message, False),)):
        return packet
    return None
