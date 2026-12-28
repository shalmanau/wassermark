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


@pytest.mark.parametrize('protection,dims', [('guard',(31,41)),('two',(38,49))])
def test_extended(protection,dims):
    rng = random.Random(5291)
    r = WordPayload(rng.randbytes(39), protection=protection)
    assert r.false_alarm < .001
    assert (r.short,r.long) == dims
    for code in (r.byte,r.pair):
        assert len(code.repair) == sum(math.comb(code.n,j) for j in range(r.t+1))
        assert not any(code.syndrome(k) for k in code.columns)
    for bits, value in [(0,None),(8,0),(8,255),(16,0),(16,65535)]:
        goal, width = r.center(value,bits)
        full = goal | ((rng.getrandbits(r.long) >> width) << width)
        for q in range(5):
            for _ in range(80):
                mask = sum(1 << i for i in rng.sample(range(r.long), q))
                hit = r.read_vector(full ^ mask)
                damage = (mask & ((1 << width)-1)).bit_count()
                if damage <= r.radius:
                    assert hit.detected and hit.value == value and hit.bits == bits
                elif protection == 'guard':
                    assert not hit.detected


def test_key_lengths_preserve_original_protocol():
    with pytest.raises(ValueError):
        WordPayload(key(), protection='two')
    with pytest.raises(ValueError):
        WordPayload(bytes(39))
    with pytest.raises(ValueError):
        WordPayload(bytes(39), protection='unknown')


def test_public_example_with_two_retyped_words(tmp_path,capsys):
    import json
    from research.word_payload.cli import main
    for extra, width, value in [([],0,None),(['--value','0'],8,0),
                                (['--value','0','--bits','16'],16,0),(['--value','65535'],16,65535)]:
        main(['encode',*extra])
        raw=capsys.readouterr().out
        w=words(raw)
        w[2]='проверяем'
        w[-1]='изменение'
        p=tmp_path/'public.txt'
        p.write_text('   '.join(w).upper())
        main(['decode',str(p)])
        v=json.loads(capsys.readouterr().out)
        assert v['detected'] and v['bits']==width and v['value']==value
        if width:
            assert len(v['binary'])==width
    k=tmp_path/'key.wmkey'
    main(['keygen',str(k)])
    assert len(k.read_bytes())==39 and not k.stat().st_mode&0o077
    with pytest.raises(SystemExit):
        main(['keygen',str(k)])
