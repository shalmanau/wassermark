"""Research alternative to the two fixed suffix bits for raw 32-bit packets.

Only the public group columns enter this finite design calculation. Neither
the application nor the evaluation reader uses this alternative.
"""

from __future__ import annotations

from wassermark.meaning_spread import Layer
from wassermark.word_payload import BinaryBasis, _indices

from .audit import B, GUARD, _columns

RAW = (1 << 32) - 1


def masks(degree):
    if 5 <= degree <= 8:
        return 0x00000316, 0xE5E5A7AF
    if degree == 9:
        return 0x0000DDCB, 0x9B962D69
    if 10 <= degree <= 13:
        return 0x00001619, 0x475327A0
    raise ValueError("unsupported P field")


def tail(raw, degree):
    a, b = masks(degree)
    return ((raw & a).bit_count() & 1) | (((raw & b).bit_count() & 1) << 1)


def changes(degree, k):
    """Enumerate all raw-message differences within k+1 consecutive groups.

    For a fixed field degree the longest layout includes all shorter layouts.
    Each dependent column adds a generator of the nullspace of A, B, guard
    and raw selector. Track the next 34 bits on this nullspace.
    """
    if k not in (2, 3):
        raise ValueError("select windows of three or four source groups")
    n = 1 << degree
    layer = Layer(n, B)
    prefix = layer.r + GUARD + 1
    low = (1 << prefix) - 1
    cols = list(_columns(layer, 0, n))
    for start in range(n - k):
        window = cols[B * start : B * (start + k + 1)]
        pivots = BinaryBasis()
        values = [0]
        for j, c in enumerate(window):
            residue, previous = pivots.reduce(c & low)
            if residue:
                pivots.add(c & low, j)
                continue
            delta = c
            for index in _indices(previous):
                delta ^= window[index]
            extra = delta >> prefix
            values.extend([x ^ extra for x in values])
        for x in values[1:]:
            if x & RAW:
                yield start, x & RAW, (x >> 32) & 3


def second_mask(first, differences):
    """Given the first parity, construct the second by binary elimination."""
    rows = [0] * 33
    for raw, suffix in differences:
        if ((first & raw).bit_count() ^ suffix) & 1:
            continue
        # Coefficients occupy bits 1..32, with the right-hand side in bit 0.
        row = (raw << 1) | (1 ^ (suffix >> 1))
        while row:
            pivot = row.bit_length() - 1
            if not pivot:
                return None
            if not rows[pivot]:
                rows[pivot] = row
                break
            row ^= rows[pivot]
    result = 0
    for pivot, row in enumerate(rows):
        if row and (((row >> 1) & result).bit_count() ^ row) & 1:
            result |= 1 << (pivot - 1)
    return result


def compare(degree, k):
    """Count windows with two or more raw payloads under each rule."""
    old, new = set(), set()
    for start, raw, suffix in changes(degree, k):
        if not suffix:
            old.add(start)
        if suffix == tail(raw, degree):
            new.add(start)
    return len(old), len(new)


if __name__ == "__main__":
    for lo, hi in ((5, 8), (9, 9), (10, 13)):
        constraints = {
            (u, v)
            for d in range(lo, hi + 1)
            for k in ((2, 3) if d <= 9 else (2,))
            for _, u, v in changes(d, k)
        }
        first, expected = masks(lo)
        assert second_mask(first, constraints) == expected
        print(f"d={lo}..{hi}  constraints={len(constraints)}  a={first:08x}  b={expected:08x}")
    print("n  old3  new3  old4  new4")
    for d in range(5, 14):
        print(1 << d, *compare(d, 2), *compare(d, 3))
