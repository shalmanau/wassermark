from itertools import product
import math
import random

import pytest

from wassermark.word_payload import BinaryBasis, Pair, PROFILES, ShortBCH, WordPayload, bit_masks
from wassermark.wordcode import words


def key():
    return random.Random(273631).randbytes(37)


@pytest.mark.parametrize('alpha', list(PROFILES))
def test_unique_distance_five(alpha):
    r = WordPayload(key(), alpha=alpha)
    for code in (r.byte, r.pair):
        all_h = {code.syndrome(e) for e in bit_masks(code.n)}
        assert len(all_h) == len(code.repair) == 1+code.n+math.comb(code.n, 2)
        assert all(code.syndrome(c) == 0 for c in code.columns)
        for i in [0, 1, 13, code.count-1]:
            for e in bit_masks(code.n):
                assert code.decode(code.encode(i) ^ e) == (i, e.bit_count())
        with pytest.raises(ValueError):
            code.encode(code.count)


@pytest.mark.parametrize('alpha', list(PROFILES))
def test_bit_state_and_family(alpha):
    r = WordPayload(key(), alpha=alpha)
    for bits, value in [(0, None), (8, 0), (8, 255), (16, 0), (16, 255), (16, 65535)]:
        goal, width = r.center(value, bits)
        assert width == (r.long if bits == 16 else r.short)
        for padding in [0, (1 << r.long)-(1 << width)]:
            for e in bit_masks(r.long):
                x = r.read_vector((goal | padding) ^ e)
                assert (x.detected, x.bits, x.value) == (True, bits, value)
                assert x.distance == (e & ((1 << width)-1)).bit_count()
                assert 0 < x.p <= r.false_alarm <= alpha
    assert r.false_alarm > alpha*.88
    assert not r.decode('Пять простых и коротких слов.').detected


def test_basis_exhaustive():
    sample = random.Random(724)
    for n in range(1, 8):
        for k in range(10):
            columns = [sample.randrange(1 << n) for j in range(k)]
            a = BinaryBasis()
            for j, v in enumerate(columns):
                a.add(v, j)
            def multiply(mask):
                x = 0
                for j, v in enumerate(columns):
                    if (mask >> j) & 1:
                        x ^= v
                return x
            attainable = {multiply(mask) for mask in range(1 << k)}
            assert len(attainable) == 2**a.rank
            for point in range(1 << n):
                residual, recipe = a.reduce(point)
                assert (residual == 0) == (point in attainable)
                assert multiply(recipe) == point ^ residual


def test_costed_editor_and_one_edit():
    # Build artificial single-column binary switches to test the interface.
    r = WordPayload(key())
    w = {}
    for letters in product('abcdefghijklm', repeat=3):
        s = ''.join(letters)
        w.setdefault(r.vector(s), s)
        if len(w) == r.long+1:
            break
    assert len(w) == r.long+1
    parts = ['Обычный текст содержал достаточно слов для этой маленькой проверки.']
    parts += [Pair(w[0], w[1 << j], 2.) for j in range(r.long)]
    parts += [Pair(w[0], w[1 << j], 1.) for j in range(r.long)]
    lattice = r.prepare(parts)
    assert lattice.rank(8) == lattice.rank(0) == r.short
    assert lattice.rank(16) == r.long
    for bits, value in [(0, None), (8, 1), (16, 12)]:
        out = lattice.encode(value, bits=bits)
        assert out and all(j > r.long for j in out.changed)
        v = words(out.text)
        resized = ' \n '.join(v).upper()
        assert r.decode(resized) == r.decode(out.text)
        for i in range(len(v)):
            for change in ([], ['эксперимент'], ['new', v[i]]):
                s = ' '.join(v[:i] + change + v[i+1:])
                hit = r.decode(s)
                assert hit.detected and hit.value == value and hit.bits == bits


def test_sparse_and_invalid():
    r = WordPayload(key())
    assert r.prepare(['a b c d e f g h i j']).rank(16) == 0
    assert r.encode(['']) is None
    with pytest.raises(TypeError):
        r.prepare('abcdef')
    for v, b in [(1, 0), (True, 8), (-1, 8), (256, 8), (65536, 16), (0, 4), (None, 8)]:
        with pytest.raises(ValueError):
            r.center(v, b)
    with pytest.raises(ValueError):
        WordPayload(b'')
    with pytest.raises(ValueError):
        WordPayload(key(), alpha=.02)
    with pytest.raises(ValueError):
        Pair('', '', float('nan'))
    with pytest.raises(ValueError):
        ShortBCH(5, 32)
    with pytest.raises(ValueError):
        r.read_vector(-1)
