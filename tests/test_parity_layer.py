"""Every parity, exact conditional tail and the previous most-significant-bit test."""
from itertools import product
import numpy as np
import pytest
from research.layered import parity, parity_screen as ps, core
from research.local_reliability.score import FIXED


def test_precommitted_choice_and_replication():
    result = parity.estimate()
    assert result['eligible'] and result['selected'] == 8
    assert result['masks']['8']['repeats'] == 512
    assert sum(x['repeats'] for x in result['masks'].values()) == 512


def test_all_kernels_and_exact_conditional_tail():
    matrix = np.arange(32,dtype=np.uint32)[:,None]>>np.arange(5,dtype=np.uint32)&1
    z = np.array([4,19],dtype=np.uint16)
    kind = np.array([0,1],dtype=np.uint8)
    tables = (FIXED,tuple(reversed(FIXED)))
    for m in parity.MASKS:
        fixed = ps.reduce_rows(matrix,m)
        symbols = core.translate(np.zeros(32,dtype=np.uint16),fixed,1)
        bits = parity.PARITY[m-1]
        assert not np.any(bits[symbols])
        assert sorted(np.bincount(symbols,minlength=32)) == [0]*16+[2]*16
        actual = np.array([tables[0][x]+tables[1][y] for x,y in product(range(32),repeat=2)
                           if bits[x] == bits[z[0]] and bits[y] == bits[z[1]]])
        dist = ps.conditional(z,kind,m,tables)
        assert len(actual) == 256
        for score,p in enumerate(dist):
            expected = np.mean(actual>=score)
            assert expected <= p+1e-14 and p <= expected+1.1e-9


def test_high_bit_is_original_and_strict_beta():
    rng = np.random.default_rng(202701)
    tables = ps.profiles()['by_word']
    for n in (10,53):
        z = rng.integers(32,size=n,dtype=np.uint16)
        kind = rng.integers(2,size=n,dtype=np.uint8)
        m = ps.reduce_rows(rng.integers(1<<17,size=(n,5),dtype=np.uint32),16)
        assert ps.evaluate(z,m,kind,16,tables) == core.evaluate(z,m,kind,1,tables)
        with pytest.raises(ValueError):
            ps.evaluate(z,m,kind,8,tables)
    d = core.Decision(.003,1.,.003,.003,8,207,True)
    assert ps.status(d,8,207,.01) == 'partial'
    assert ps.status(d,8,207,.001) == 'absent'
