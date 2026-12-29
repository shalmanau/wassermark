"""Bitwise compatibility tests for optional CPU acceleration."""
import shutil
from types import SimpleNamespace
import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers',minversion='4.57.6')

from research.certmark import channel,speed
from research.certmark.evaluate import presence


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    if not shutil.which('g++'):
        pytest.skip('GNU C++ is optional for the speed test')
    return speed.compile_cpp(tmp_path_factory.mktemp('cpp'))


@pytest.mark.parametrize('bits',[8,16])
def test_vector_scores(native,bits):
    reader = channel.Reader(channel.domain(3253,bits),bits)
    samples = [[],[0]*2,[3,2,1,0]*3,[151642,0,1,1,3,7,9,13,16,152]]
    if bits==8:
        samples.append(list(range(1025)))
    for ids in samples:
        ref,count = reader.upstream(ids)
        for backend in [None,native]:
            actual,n = speed.vector_scores(reader,ids,backend)
            assert count==n
            np.testing.assert_array_equal(actual.view(np.uint64),ref.view(np.uint64))


def test_speed_decisions(native):
    class Tok:
        def encode(self,text,**kwargs):
            return SimpleNamespace(ids=[ord(t) for t in text])

    bench = speed.Bench(Tok(),3253,native)
    sample = 'The quick brown fox jumps over the lazy dog.'
    desc,count = speed.measure(bench,sample,np.random.default_rng(42))
    assert count==2*3*(256+65536)
    assert set(desc)=={'8','16','joint'}
    assert all(min(row.values())>0 for row in desc.values())
    assert presence(bench.s5.local,sample)==bench.s5.candidates(sample)[0]
    with pytest.raises(ValueError):
        bench.read('too short','author',8)
