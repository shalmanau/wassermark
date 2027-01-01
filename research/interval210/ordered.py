"""Count and select the values of an affine binary observation in an interval."""

from __future__ import annotations


class Ordered:
    """One top pivot per row. The rank bits are indices in *sorted* order."""

    def __init__(self, width, origin, columns):
        if type(width) is not int or width < 1 or not 0 <= origin < 1 << width:
            raise ValueError("invalid width or origin")
        self.width = width
        self.base = origin
        self.rows = {}
        for i, v in enumerate(columns):
            if not 0 <= v < 1 << width:
                raise ValueError("invalid column")
            mask = 1 << i
            while v:
                j = v.bit_length() - 1
                if j not in self.rows:
                    self.rows[j] = (v, mask)
                    break
                x, y = self.rows[j]
                v ^= x
                mask ^= y
        self.rank = len(self.rows)
        self.size = 1 << self.rank
        self.order = sorted(self.rows, reverse=True)

    def before(self, stop):
        """Number of distinct values less than stop, including the empty support."""
        if stop <= 0:
            return 0
        if stop >= 1 << self.width:
            return self.size
        value = self.base
        remainder = self.rank
        tally = 0
        for bit in range(self.width - 1, -1, -1):
            other = (value ^ stop) >> bit & 1
            if bit in self.rows:
                remainder -= 1
                if stop >> bit & 1:
                    tally += 1 << remainder
                if other:
                    value ^= self.rows[bit][0]
            elif other:
                return tally + ((1 << remainder) if stop >> bit & 1 else 0)
        return tally

    def select(self, i):
        """Return the integer at index i and a support in the original columns."""
        if not 0 <= i < self.size:
            raise IndexError("rank outside affine space")
        value = self.base
        support = 0
        for j, k in enumerate(self.order, 1):
            if (value >> k ^ i >> (self.rank - j)) & 1:
                x, y = self.rows[k]
                value ^= x
                support ^= y
        return value, support

    def window(self, lo, hi):
        if not 0 <= lo <= hi <= 1 << self.width:
            raise ValueError("invalid range")
        return range(self.before(lo), self.before(hi))
