"""One self-delimiting payload for both local error-control profiles.

The byte budget of an input is distinct from the entropy in its spelling.
Leading zeros and letter case are significant. Read the low bits first.
"""

from __future__ import annotations

import re

from . import meaning_alphabets as alpha
from . import meaning_compact as language
from . import meaning_frame as standard
from .meaning_text import valid_message

MAX_BITS = 96
# 0, 10, 110, 1110, 11110, 111110, 111111 in wire order.
_RAW = {4: 0, 5: 4, 8: 5}
_OTHER = (1, 2, 3, 6, 7, 9, 10, 11)


def _prefixed(number, data, n):
    length = min(number + 1, 6)
    return ((data << length) | ((1 << number) - 1), n + length)


def pack(message):
    if not isinstance(message, str) or not valid_message(message):
        return
    forms = []
    if len(message) % 2 == 0 and re.fullmatch(r"[a-f0-9]{2,22}", message):
        size = len(message) // 2
        if size in _RAW:
            forms.append(_prefixed(_RAW[size], int(message, 16), 8 * size))
        elif size in _OTHER:
            forms.append(
                _prefixed(6, int(message, 16) << 3 | _OTHER.index(size), 8 * size + 3)
            )
    if (item := language.pack(message)) is not None:
        forms.append(_prefixed(1, *item))
    if (item := alpha.frame(message)) is not None:
        forms.append(_prefixed(2, item[0] >> alpha.CHECK, item[1] - alpha.CHECK))
    forms.append(_prefixed(3, *standard.serialize(message)))
    best = min(forms, key=lambda pair: pair[1])
    if best[1] <= MAX_BITS:
        return best


def unpack(value):
    """Truncate the channel to a fixed width before decoding a canonical prefix."""
    if type(value) is not int or value < 0:
        return
    value &= (1 << MAX_BITS) - 1
    n = 0
    while n < 6 and value & (1 << n):
        n += 1
    suffix = value >> min(n + 1, 6)
    if n == 1:
        message = language.unpack(suffix)
    elif n == 2:
        message = alpha.parse((suffix << alpha.CHECK) | alpha.TAG)
    elif n == 3:
        message = standard.deserialize(suffix, MAX_BITS - 4)
    else:
        if n == 6:
            size = _OTHER[suffix & 7]
            suffix >>= 3
        else:
            size = {0: 4, 4: 5, 5: 8}[n]
        message = format(suffix & ((1 << (8 * size)) - 1), f"0{2 * size}x")
    if message:
        canonical = pack(message)
        if canonical is not None and value & ((1 << canonical[1]) - 1) == canonical[0]:
            return message
