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


@pytest.mark.parametrize('family',['ar','fast'])
def test_tiny_control_active(family):
    from types import SimpleNamespace
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from research.certmark import generate as control
    from research.walsh_clock import r2s
    from wassermark.qwen25 import Qwen25

    class Letters:
        def encode(self,text,**kwargs):
            return SimpleNamespace(ids=[ord(t) for t in text])

        def decode(self,ids,**kwargs):
            return ''.join(chr(t) if 32<=t<127 else chr(97+t%26) for t in ids)

    cfg = Qwen2Config(vocab_size=152064,hidden_size=8,intermediate_size=12,num_hidden_layers=1,
                      num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=2048,
                      tie_word_embeddings=False)
    cfg._attn_implementation = 'sdpa'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3311)
        net = Qwen25(Qwen2ForCausalLM(cfg).eval(),Letters(),family)
    warm = dict(r2s.base.WARMUP,answer='Heat.')
    for arm in ('raw16','words16'):
        q = dict(control.request(0,warm,arm),chunk_bits=8)
        prompt = control.r3.initial(net.tokenizer,q)
        trial = control.Trial(net.tokenizer,q,prompt)
        assert trial.writer.chunks==[q['payload']//256,q['payload']%256]
        record = control.sample(net,q,prompt,8,.75)
        assert record['model']==family and record['tokens']<=8
        assert record['arm']==arm and record['forwards']>0
        assert record['chunk_bits']==8 and record['bits']==16
        assert record['payload']==q['payload'] and record['source']=='warmup'


def test_blinded_split_assignment(tmp_path):
    import json
    from research.certmark import blind
    keys = [k for group in blind.permutations(two_bytes=True) for k in group]
    assert len(set(keys))==len(keys)==24
    assert {k[1] for k in keys}=={'raw16','words16'}
    rows = {k:dict(text='anonymous '+str(j)) for j,k in enumerate(keys)}
    sources = [dict(prompt='neutral',support='fixed',answer='ok')]*6
    blind.packet(sources,rows,tmp_path,two_bytes=True)
    blind.packet(sources,rows,tmp_path,two_bytes=True,check_only=True)
    p = tmp_path/'ratings.txt'
    p.write_text(('112 012 220 222\n')*6)
    assert set(blind.ratings(p,two_bytes=True))==set(rows)
    with pytest.raises(ValueError):
        blind.ratings(p)
    assert (tmp_path/'06.txt').read_text().splitlines()[-1]=='4 anonymous 23'


def test_three_way_byte_readout(engine):
    from types import SimpleNamespace
    from research.certmark import channel, evaluate as audit
    from research.certmark.split_evaluate import TwoByte
    from research.walsh_clock.r2s import secret
    from wassermark.local_race import LocalRace

    class Letters:
        def encode(self,text,**kwargs):
            return SimpleNamespace(ids=[ord(t) for t in text])

    text = 'One small reader checks the whole ordinary passage here.'
    tok,key = Letters(),3461
    d = LocalRace(tok,secret(key))
    readers = {8:channel.Reader(channel.domain(key,8),8),
               16:TwoByte(channel.domain(key,16),engine)}
    row = dict(text=text,ids=tok.encode(text).ids,channel='raw',arm='raw16',
               bits=16,payload=217)
    trial = audit.assess(row,'220',d,readers)
    assert trial['strict']
    out = trial['scores']
    assert out['native_known']==out['display_known']
    assert out['joint']['0.001']['forced']['n']==5
    assert out['joint']['0.01']['clean']==out['joint']['0.01']['typed']
    assert out['bits']['1.0']['forced']['bits']==80
