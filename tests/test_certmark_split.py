"""Original chunk order, repeated contexts, complete hypothesis and refusal."""
import shutil
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers',minversion='4.57.6')

from research.certmark import split, speed, upstream as cm


@pytest.fixture(scope='module')
def engine(tmp_path_factory):
    if not shutil.which('g++'):
        pytest.skip('GNU C++ is optional for the speed test')
    return speed.compile_cpp(tmp_path_factory.mktemp('cpp'))


@pytest.mark.parametrize('bits',[2,8,16])
def test_original_filter_and_repeated_context(bits,engine):
    key,tokenizer = 157,[9,21,4]
    generator = torch.Generator()
    generator.manual_seed(7)
    writer = split.ChunkWriter(None,'raw',key,bits,0x732f,np.random.default_rng(42),tokenizer)
    official = cm.CertMarkProcessor(format(writer.message,'016b'),key,.75,chunk_bits=bits)
    assert writer.chunks==official.chunks
    for i in range(18):
        raw = torch.randn(512,generator=generator)
        p = cm.sampler_law(raw,.75)
        prefix = ([2,4,8]*8)[:i] if i<9 else list(range(3,i+3))
        value = writer.draw(p,list(range(len(raw))),prefix)
        expected = official(torch.tensor([tokenizer+prefix]),raw[None])
        assert value==int(expected.argmax())
    assert writer.repeated>0 and writer.message==0x732f
    dec = split.ChunkReader(key,bits,engine)
    for ids in ([],tokenizer,[3,4,5]*8,list(range(35))):
        s,n = dec.evaluate(ids,verify=True)
        if len(ids)<4:
            assert split.summarize(s,n,30)['main']==1.
        if bits==16:
            r = split.channel.summarize(s[0],int(n[0]),30)
            d = split.summarize(s,n,30)
            assert d['guess']==r.decision.guess and d['main']==r.decision.p


def test_partial_is_not_certified():
    score = np.zeros((2,256))
    score[0,7],score[1,44] = 1000.,1.
    n = np.asarray([8,100])
    d = split.summarize(score,n,78)
    assert d['main']==d['author']==1. and d['pooled']<.001
    assert d['guess']==7*256+44
    score[1,43] = 1.
    tied = split.summarize(score,n,78)
    assert tied['tie'] and tied['pooled']==1.
