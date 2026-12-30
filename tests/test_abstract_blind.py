"""Reproducible checks for the blind, forced summary reader."""
from itertools import combinations

import numpy as np
import pytest

from wassermark.abstract_blind import decode, encode


def test_small_exhaustive():
    # 35 paths. The beam can retain every candidate. Independent exhaustive
    # search in received-vector space checks the exact objective and tie rule.
    rng = np.random.default_rng(10843)
    x = rng.normal(size=(7, 40))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    importance = np.arange(7)
    g = np.random.default_rng([84, 2, 67]).standard_normal((3, 10, 40))
    g = (g - g.mean(axis=0)) / np.sqrt(2)
    for value in (0, 3, 8, 24, 31, 48, 51, 63):
        def objective(path):
            scores = (g * x[list(path), None, :]).sum(axis=(0, 2))
            margins = []
            for part, symbol in ((scores[:8], value % 16), (scores[8:], value >> 4)):
                signed = np.column_stack((part, -part)).ravel()
                margins.append(signed[symbol] - np.delete(signed, symbol).max())
            reward = .25 * sum(path) / (6 * np.sqrt(3)) + .2 * (0 in path)
            return min(margins) > 0, min(margins) + .16*np.mean(margins) + reward

        best = max(combinations(range(7), 3), key=objective)
        assert encode(x, value, 6, 3, seed=67, importance=importance) == best
        assert (decode(x[list(best)], 6, seed=67) == value) == objective(best)[0]


@pytest.mark.parametrize("bits", range(1, 13))
def test_round_trip(bits):
    x = np.random.default_rng(7404).normal(size=(24, 64))
    scaled = x * np.arange(1, 25)[:, None]
    value = (1 << bits) - 1
    chosen = encode(x, value, bits, 12, 31)
    assert len(chosen) == 12 and tuple(sorted(set(chosen))) == chosen
    assert encode(scaled, value, bits, 12, 31) == chosen
    selected = x[list(chosen)]
    assert decode(selected, bits, 31) == decode(scaled[list(chosen)], bits, 31)
    if bits <= 4:
        assert decode(selected, bits, 31) == value


def test_degenerate_summary_forced_read():
    x = np.ones((8, 4))
    assert encode(x, 255, 8, 8) == tuple(range(8))
    # No vector differences, no evidence of data.
    assert decode(x, 8) == 0


def test_bad_inputs():
    x = np.ones((5, 3))
    for arg in (x[:1], x[:, :0], x * np.nan, x[0], x * 0):
        with pytest.raises(ValueError):
            decode(arg, 8)
    for value, bits, k in [(-1, 8, 4), (256, 8, 4), (0, 13, 4), (1, 1, 1),
                           (0, 0, 4), (.2, 2, 4), (0, 1, 7), (0, 1, True)]:
        with pytest.raises(ValueError):
            encode(x, value, bits, k)
    with pytest.raises(ValueError):
        encode(x, 1, 4, 3, importance=[0, 1])
    with pytest.raises(ValueError):
        decode(x, 4, -1)


def test_synthetic_channel():
    rng = np.random.default_rng(84027)
    for bits in (4, 8):
        clean = both = 0
        for _ in range(32):
            x = rng.normal(size=384) + rng.normal(size=(20,384))
            value = rng.integers(1 << bits)
            y = x[list(encode(x, value, bits, 10))]
            z = y + rng.normal(0, .3, y.shape)
            ok = decode(y, bits) == value
            clean += ok
            both += ok and decode(z, bits) == value
        print(f"{bits} bits: {clean}/32 clean, {both}/32 both")
        assert clean >= 24 and both >= 16
