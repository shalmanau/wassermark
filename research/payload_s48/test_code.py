"""Brute-force checks on small alphabets plus full-size arithmetic checks."""
from itertools import product

import numpy as np
import pytest

from .code import (BEST, DAMAGE, HIGH, LAW, MASK, OFFSET, Q, W, Field, all_scores,
                   counterexample, index, project, read, symbols)


def test_cutoffs_and_damage_by_enumeration():
    for n in (1, 2, 3):
        mass = np.bincount([sum(W[list(y)]) for y in product(range(Q), repeat=n)])
        tail = mass[::-1].cumsum()[::-1]/(Q**n)
        assert np.allclose(tail, LAW.tail(n, np.arange(len(tail))), atol=1e-17)
        for level, b in product((.01, .001), (0, 8, 16)):
            rows = np.flatnonzero((3 << b)*tail <= level)
            cutoff = int(rows[0]) if rows.size else n*HIGH+1
            assert cutoff == LAW.cutoff(n, b, level)
    for d in range(Q):
        assert DAMAGE[d] == max(int(W[d ^ x]-W[x]) for x in range(Q))
        assert DAMAGE[d] == W[d ^ BEST[d]]-W[BEST[d]]


def test_separated_messages_and_actual_field():
    all_m = [index(0, None)] + [index(b, x) for b in (8, 16) for x in range(1 << b)]
    assert len(set(all_m)) == 1+256+65536
    for b, m in ((0, 0), (16, -1), (8, 256), (16, 2**16), (1, 1)):
        with pytest.raises(ValueError):
            index(b, m)
    f = Field(86)
    ids = list(range(100, 145))
    rows = np.array([f.row(i) for i in range(len(ids))])
    base = np.array([f.base(i, h) for i, h in enumerate(ids)])
    out = all_scores(base, rows)
    for b, x in ((0, None), (8, 0), (8, 255), (16, 0), (16, 65535)):
        z = symbols(np.array([f.time(i, h, index(b, x))
                               for i, h in enumerate(ids)]))
        assert np.array_equal(z, base ^ project(rows, index(b, x)))
        assert W[z].sum() == out[b][x or 0]


def test_margin_iff_all_substitutions_keep_the_same_decision():
    rng = np.random.default_rng(42)
    n = 8
    # Shortened code of five messages. The 8-bit and 16-bit integers 0 and
    # 1 both occur, as well as a marker. Examine every substitution directly.
    widths = [0, 8, 8, 16, 16]
    values = [None, 0, 1, 0, 1]
    code = [index(b, x) for b, x in zip(widths, values, strict=True)]
    outcomes = set()
    for _ in range(180):
        rows = rng.integers(MASK+1, size=(n, 5))
        base = rng.integers(Q, size=n, dtype=np.uint8)
        shifts = project(rows, code)
        weights = W[base[:, None] ^ shifts]
        scores = weights.sum(axis=0) - np.array([40, 65, 65, 85, 85])
        top = int(scores.argmax())
        if scores[top] < 0 or np.sum(scores == scores[top]) > 1:
            continue
        margins = {0: scores[:1], 8: scores[1:3], 16: scores[3:]}
        bad = counterexample(base, rows, margins, widths[top], values[top])
        # Each of n × 32 replacements, all challengers, with both ties and refusals.
        changed = scores[None, None, :]-weights[:, None, :] + W[
            np.arange(Q)[None, :, None] ^ shifts[:, None, :]]
        failed = ((changed[:, :, top] < 0) |
                  (changed[:, :, top] <= np.delete(changed, top, axis=2).max(axis=2)))
        assert bool(failed.any()) == (bad is not None)
        if bad:
            assert failed[bad]
        outcomes.add(bool(failed.any()))
    assert outcomes == {False, True}


def test_full_message_transform_against_direct_sums():
    rng = np.random.default_rng(57)
    n = 11
    rows = rng.integers(MASK+1, size=(n, 5))
    base = rng.integers(Q, size=n, dtype=np.uint8)
    for b, totals in all_scores(base, rows).items():
        # Independent binary matrix multiplication over F2.
        m = OFFSET[b] + np.arange(1 << b)
        bits = ((m[:, None] >> np.arange(17)) & 1).astype(np.int32)
        direct = np.zeros_like(m)
        for h, row in zip(base, rows, strict=True):
            mat = ((row[:, None] >> np.arange(17)) & 1).astype(np.int32)
            x = ((bits @ mat.T) & 1) @ (1 << np.arange(5))
            direct += W[h ^ x]
        assert np.array_equal(direct, totals)


def test_fully_marked_zero_and_rejection():
    rng = np.random.default_rng(48)
    n = 50
    rows = rng.integers(MASK+1, size=(n, 5))
    for b in (0, 8, 16):
        value = 0 if b else None
        base = project(rows, index(b, value)) ^ 31
        hit = read(base, rows, .001)
        assert (hit.bits, hit.value, hit.detected, hit.certified) == (b, value, True, True)
    assert read([0]*n, np.zeros_like(rows)).reason == "outside"
    assert read([0]*5, rows[:5]).reason == "short"
