"""Lossless four-byte alternatives to the general string frame.

All profiles use the ordinary visible-word transitions. A nonzero public
prefix disjoint from the standard and one-character prefixes selects the
representation. There are no text-specific identifiers or stored payloads.
"""
from __future__ import annotations

import re
from .meaning_text import valid_message, width_for

# tag, width. Distinct low seven bits, neither zero (B) nor one (C).
_HEX = (0x16b2, 13)
_UPPER = (0x5bc3, 15)
_MIXED = (0x7644, 15)
_TEXT = (0x2d5, 10)
_ALPHABET = '0123456789abcdefABCDEF'


def _tagged(value, bits, header):
    marker, n = header
    return (value << n) | marker, bits + n


def literal(message):
    """Offer a second encoding only when it shortens the ordinary frame."""
    raw = message.encode('utf8')
    if len(raw) == 4:
        form = _tagged(int.from_bytes(raw, 'big'), 32, _TEXT)
    elif re.fullmatch('[a-fA-F0-9]{8}', message):
        if message.lower() == message:
            form = _tagged(int(message, 16), 32, _HEX)
        elif message.upper() == message:
            form = _tagged(int(message, 16), 32, _UPPER)
        else:
            rank = 0
            for c in message:
                rank = 22 * rank + _ALPHABET.index(c)
            form = _tagged(rank, 36, _MIXED)
    else:
        return None
    if form[1] < width_for(message) and valid_message(message):
        return form
    return None


def required(message):
    form = literal(message)
    return form[1] if form else width_for(message)


def extract(value):
    """Reject alternate representations, bad UTF-8, and invalid form tags."""
    for header in (_HEX, _UPPER, _MIXED, _TEXT):
        marker, n = header
        if value & ((1 << n) - 1) != marker:
            continue
        rank = (value >> n) & ((1 << (36 if header == _MIXED else 32)) - 1)
        if header == _TEXT:
            try:
                message = rank.to_bytes(4, 'big').decode('utf8')
            except UnicodeDecodeError:
                return None
        elif header == _MIXED:
            chars = []
            for _ in range(8):
                rank, i = divmod(rank, 22)
                chars.append(_ALPHABET[i])
            if rank:
                return None
            message = ''.join(reversed(chars))
        else:
            message = format(rank, '08x' if header == _HEX else '08X')
        form = literal(message)
        if form and form[0] == value & ((1 << form[1]) - 1):
            return message
        return None
    return None
