"""Integer transform parity including event collisions and numerical extremes."""
import shutil
from types import SimpleNamespace
import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers',minversion='4.57.6')

from research.certmark import native, speed
from wassermark.walsh_clock import scores


@pytest.fixture(scope='module')
def engines(tmp_path_factory):
    if not shutil.which('g++'):
        pytest.skip('GNU C++ is optional for these speed tests')
    tmp = tmp_path_factory.mktemp('cpp')
    return speed.compile_cpp(tmp),native.compile_walsh(tmp)


@pytest.mark.parametrize('bits',[8,16])
def test_transform_parity(engines,bits):
    _,f = engines
    rng = np.random.default_rng(77)
    for n in (0,1,7,128,321,1024):
        syms = rng.integers(32,size=n,dtype=np.uint16)
        rows = rng.integers(1<<bits,size=(n,5),dtype=np.uint16)
        for masks in [rows,np.zeros_like(rows),np.full_like(rows,(1<<bits)-1)]:
            observed = native.fast(f,syms,masks,bits)
            np.testing.assert_array_equal(observed,scores(syms,masks,bits))
    with pytest.raises(ValueError):
        native.fast(f,syms+32,rows,bits)
    if bits==8:
        with pytest.raises(ValueError):
            native.fast(f,syms,rows+256,bits)
    with pytest.raises(ValueError):
        native.fast(f,syms,rows[:,:4],bits)
    with pytest.raises(TypeError):
        native.fast(f,syms.astype(np.int64),rows,bits)


def test_native_decisions(engines):
    class Tok:
        def encode(self,text,**kwargs):
            return SimpleNamespace(ids=[ord(t) for t in text])

    c,f = engines
    bench = speed.Bench(Tok(),3253,c)
    text = 'Есть два способа проверить полный набор всех возможных чисел.'
    observed,n = native.measure(bench,text,f,np.random.default_rng(32),reference=True)
    assert n==2*(65536+256)
    assert set(observed)=={'joint','8','16'}
