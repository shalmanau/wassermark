"""Finite alphabets, exact scores, message independence and retyping."""
from collections import Counter
import itertools

import numpy as np
import pytest

from research.walsh_clock.check import direct, independence
from wassermark.clock_race import Classes
from wassermark.walsh_clock import B, Q, WEIGHTS, WalshClock, fwht, scores, tail


class Tiny:
    def encode(self, text, **kw):
        from types import SimpleNamespace
        return SimpleNamespace(ids=[ord(t) for t in text])

    def decode(self, ids, **kw):
        return ''.join(map(chr, ids))


def test_walsh_inverts_and_preserves_every_score():
    rng = np.random.default_rng(108)
    v = rng.integers(-500, 500, size=32)
    assert np.array_equal(fwht(fwht(v)), v*32)
    assert independence() == 56
    for _ in range(5):
        y = rng.integers(Q, size=17, dtype=np.uint16)
        a = rng.integers(256, size=(17, B), dtype=np.uint16)
        a[0] = 0
        a[1] = a[1, 0]
        for one in (True, False):
            got = scores(y, a, 8, single=one)
            assert np.array_equal(got, direct(y, a, 8, single=one))


def test_discrete_tail_short_cases():
    for n in range(4):
        dist = Counter(sum(seq) for seq in itertools.product(WEIGHTS, repeat=n))
        for s in range(-1, int(WEIGHTS.max())*n + 2):
            expected = sum(count for score, count in dist.items() if score >= s) / Q**n
            p = tail(n, s)
            assert p >= expected
            assert np.isclose(p, expected, rtol=1.e-10, atol=1.e-14)


@pytest.mark.parametrize('bits', [8, 16])
@pytest.mark.parametrize('mirror', [False, True])
def test_actual_symbols_match_decoder(bits, mirror):
    key, m = bytes(range(32)), (1 << bits) - 25
    classes = Classes(Tiny())
    sender = WalshClock(classes, key, bits=bits, message=m, mirror=mirror)
    observer = WalshClock(classes, key, bits=bits, mirror=mirror)
    counts = classes.histogram('the sun the moon the sun yellow yellow')
    y, a = observer.tables(counts)
    expected = [int(sender.uniform(c, i)*Q) for c, n in counts.items() for i in range(n)]
    assert int(WEIGHTS[expected].sum()) == scores(y, a, bits)[m]
    assert sum(t >> (B-1) for t in expected) == scores(y, a, bits, single=True)[m]
    with pytest.raises(ValueError):
        observer.uniform(b'x', 0)
    assert sender.detect('the sun the moon the sun yellow yellow') == observer.detect(
        'THE sun, THE       MOON. the sun yellow yellow!')


def test_mixed_edits_and_repeated_class_indices():
    classes = Classes(Tiny())
    observer = WalshClock(classes, bytes(32))
    assert observer.detect('!!!').accepted() is None
    assert observer.detect('A tiny example').p == 1.
    left, right = classes.histogram('a a a a a a a'), classes.histogram('a a b a a a a')
    assert (left & right).total() == 6
    x, y = observer.tables(left), observer.tables(right)
    assert np.array_equal(x[0][:6], y[0][:6])
    assert np.array_equal(x[1][:6], y[1][:6])
    assert not np.array_equal(x[1][-1], y[1][-1])


def test_session_sampler_maps_to_actual_ids():
    rng = np.random.default_rng(63)
    race = WalshClock(Classes(Tiny()), rng.bytes(32), bits=8, message=201)
    sampler = race.sampler(rng)
    draw = [sampler.draw(np.array([.5, .5]), [97, 98]) for _ in range(40)]
    assert sampler.counts == Counter(bytes([v]) for v in draw)
    assert all(v in (97, 98) for v in draw)
