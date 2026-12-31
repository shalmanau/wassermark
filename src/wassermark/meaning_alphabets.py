"""One checked prefix for short enumerative text codes (S182).

Widths include the common tag. As in meaning_frame, classes receive
consecutive canonical words, with the low bit transmitted first.
"""
from __future__ import annotations

from bisect import bisect_right

from .meaning_frame import _ASCII, _EN, _NUM, _RU, _Class, _letters, _reverse
from .meaning_literal import literal
from .meaning_text import valid_message, width_for

TAG = 0x15B7
CHECK = 13
_MAX_WIDTH = 41
_DEPTH = _MAX_WIDTH - CHECK


def _classes():
    yield _letters(26, _RU, _RU, 2)
    for size, digits, en, ru in ((3, 29, 32, 34), (4, 31, 34, 39)):
        yield _letters(digits, _NUM, _NUM, size)
        for lower, plain, caps in ((_EN, en, 33 if size == 3 else 36), (_RU, ru, ru + 1)):
            upper = lower.upper()
            yield _letters(plain, lower, lower, size)
            yield _letters(caps, upper, upper, size)
            yield _letters(caps, upper, lower, size)
    yield _letters(39, _ASCII, _ASCII, 3)
    yield _letters(41, _ASCII, _ASCII, 4)
    mixed = _ASCII + _RU + _RU.upper()
    yield _letters(41, mixed, mixed, 3)
    yield _letters(32, "".join(map(chr, range(0x1F000, 0x20000))))
    yield _Class(40, 0x110000, 1, "scalar")


def _catalogue():
    """Align the start of each class on a common 28-bit scale after TAG."""
    records = []
    start = 0
    for spec in sorted(_classes(), key=lambda s: s.width):
        step = 1 << (_MAX_WIDTH - spec.width)
        stop = start + step * spec.count
        if start % step or stop > 1 << _DEPTH:
            raise ArithmeticError("short alphabet codes exceed prefix allocation")
        records.append((start, spec))
        start = stop
    return tuple(records), tuple(start for start, _ in records)


_RECORDS, _STARTS = _catalogue()


def _pack(start, spec, rank):
    word = (start >> (_MAX_WIDTH - spec.width)) + rank
    return TAG | (_reverse(word, spec.width - CHECK) << CHECK), spec.width


def frame(message: str) -> tuple[int, int] | None:
    """Offer the shortest canonical word only when it saves local editor bits."""
    if not isinstance(message, str) or not 1 <= len(message) <= 4:
        return None
    if not message.isprintable() or not valid_message(message):
        return None
    for start, spec in _RECORDS:
        if len(message) != spec.size or (rank := spec.rank(message)) is None:
            continue
        # The local B reader checks two extra bits. Literal F already includes
        # its check, and flexible eight-character HEX is outside this tree.
        extra = literal(message)
        prior = extra[1] if extra else width_for(message) + 2
        if spec.width < prior:
            return _pack(start, spec, rank)
        break
    return None


def parse(value: int) -> str | None:
    """Accept an exact canonical prefix, ignoring any higher carrier bits."""
    if type(value) is not int or value < 0 or value & ((1 << CHECK) - 1) != TAG:
        return None
    prefix = _reverse((value >> CHECK) & ((1 << _DEPTH) - 1), _DEPTH)
    start, spec = _RECORDS[bisect_right(_STARTS, prefix) - 1]
    rank = (prefix - start) >> (_MAX_WIDTH - spec.width)
    if rank >= spec.count or (message := spec.unrank(rank)) is None:
        return None
    canonical = frame(message)
    if canonical != (value & ((1 << spec.width) - 1), spec.width):
        return None
    return message
