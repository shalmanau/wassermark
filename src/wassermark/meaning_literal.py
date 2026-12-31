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


def protected_frame(profile, form):
    """Reuse the legacy sentence label and reserve disjoint nonzero type bits."""
    from .meaning_text import BITS, CHECK
    if not profile.protected or form is None:
        return None
    gap = profile.check - CHECK
    total = form[1] + gap
    if total > profile.n*BITS or profile.label_bits > gap+6:
        return None
    # The low (label_bits - gap) bits must remain clear at transmission.
    # Keep the type discriminator above them. This packs 4 bytes in
    # 32 + gap + 13 bits for lowercase HEX even with single-sentence repair.
    for i, header in enumerate((_HEX, _UPPER, _MIXED, _TEXT), 1):
        m, k = header
        if form[0] & ((1 << k)-1) == m:
            prefix = (i << (gap + 6)) | (1 << (gap+k-1))
            return ((form[0] >> k) << (gap + k)) | prefix, total


def protected_extract(profile):
    """Decode a protected variant. No length, switch or model at the reader."""
    from .meaning_text import BITS, CHECK
    gap = profile.check - CHECK
    if (not profile.protected or profile.n*BITS < 42 + gap
            or profile.label_bits > gap+6):
        return None
    value, changed = profile._repair(profile.value())
    if value is None:
        return None
    for i, header in enumerate((_HEX, _UPPER, _MIXED, _TEXT), 1):
        m, k = header
        prefix = (i << (gap+6)) | (1 << (gap+k-1))
        if value & ((1 << (gap+k))-1) != prefix:
            continue
        msg = extract((value >> gap >> k << k) | m)
        if msg is not None and protected_frame(profile, literal(msg)):
            return msg, changed
        return None


def accepts_flexible(message):
    """Extra representations for exactly 32 arbitrary bits, never a truncation."""
    return re.fullmatch("[a-f0-9]{8}", message) is not None


def squeeze(value):
    """Free one formatting bit between the 12-bit marker and 32-bit data."""
    n = _HEX[1] - 1
    return (value & ((1<<n)-1)) | ((value >> (n+1)) << n)


def flexible_read(value):
    tag,count=_HEX
    if (value ^ tag) & ((1<<(count-1))-1):
        return None
    return format((value >> count) & ((1<<32)-1), "08x")


def minimum_required(message, count):
    """Shortest frame eligible at this length, before the actual search."""
    from .meaning_alphabets import frame
    from .meaning_junction import eligible

    small = frame(message)
    if small and eligible(count, small[1]):
        return small[1]
    return local_required(message)


def local_required(message):
    return required(message) - int(accepts_flexible(message)) + (2 if literal(message) is None else 0)
