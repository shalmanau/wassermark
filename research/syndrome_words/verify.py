"""Finite mechanical checks of the common header and all awarded code points."""
import argparse
from functools import reduce
from itertools import chain
import json
from operator import xor
from pathlib import Path

from wassermark.syndrome_words import SyndromeWords, WIDTHS
from wassermark.word_payload import _indices, bit_masks


def check(mode, alpha):
    key = bytes(range(38))
    codec = SyndromeWords(key, protection=mode, alpha=alpha)
    d, D = codec.short, codec.long
    seen = set()
    prefixes = set()
    for b, v in chain([(0, None)], ((8, i) for i in range(256)),
                      ((16, i) for i in range(65536))):
        x, width = codec.center(v, b)
        prefix = x % 2**d
        assert (x, width) not in seen and prefix not in prefixes
        assert (x ^ codec._offset) & codec.tag == 0
        if width == d:
            prefixes.add(prefix)
        seen.add((x, width))
        # Nonzero arbitrary unused suffix for every short codeword.
        y = codec.read_vector(x | (2**D-2**width))
        assert y.detected and (y.bits, y.value, y.distance) == (b, v, 0)
    assert len(seen) == 65793 and len(prefixes) == 257
    n = 0
    for s in bit_masks(63, codec.t):
        diff = reduce(xor, (codec.colors[j] for j in _indices(s)), 0)
        assert codec.code.repair[diff & codec.tag] == s
        b, v = [(0, None), (8, 255), (16, 2026)][n % 3]
        x, width = codec.center(v, b)
        y = codec.read_vector((x | (2**D-2**width)) ^ diff)
        assert y.detected and (y.bits, y.value, y.distance) == (b, v, s.bit_count())
        n += 1
    assert n == len(codec.code.repair)
    assert codec.false_alarm == n*(257/2**d+65536/2**D)
    return dict(protection=mode, alpha=alpha, d=d, D=D, centers=len(seen), supports=n,
                size=codec.false_alarm)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    reports = []
    for mode, alpha in WIDTHS:
        row = check(mode, alpha)
        print(row, flush=True)
        reports.append(row)
    p.parse_args().out.write_text(json.dumps(reports, indent=2)+"\n")
