"""Both real attention implementations on tiny random matrices, no downloads."""
from types import SimpleNamespace
import pytest

torch=pytest.importorskip('torch')
from research.paired_prose.run import ARMS, ar, fast, reader, Sampler
from wassermark.qwen25 import MASK, PAD, END, START, Qwen25


class Alphabet:
    def encode(self,text,**kw):
        return SimpleNamespace(ids=[ord(c) for c in text])

    def decode(self,ids,**kw):
        return ''.join(chr(97+i%26) for i in ids)


@pytest.fixture(scope='module')
def tiny():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(101)
    conf=Qwen2Config(vocab_size=MASK+1,hidden_size=8,intermediate_size=16,num_hidden_layers=1,
                     num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512)
    conf._attn_implementation='sdpa'
    return Qwen2ForCausalLM(conf).eval()


@pytest.mark.parametrize('family',['ar','fast'])
@pytest.mark.parametrize('length',[30,32])
def test_one_complete_block_boundary(tiny,family,length):
    net=Qwen25(tiny,Alphabet(),family)
    fn=ar if family=='ar' else fast
    for arm in ARMS:
        s=Sampler(reader(net.tokenizer,arm,3011),arm,58000,torch.zeros(PAD))
        out=fn(net,[2]*length,s,5)
        assert len(out)==5 and all(0<=v<PAD for v in out)
        assert s.forwards>=5
        assert s.decisions==5
        assert s.unavailable==0
        if arm=='raw':
            assert len(s.raced)==5


@pytest.mark.parametrize('length',[30,32,63])
def test_known_fast_boundary_and_stop(length):
    class Fixed:
        device='cpu'
        def block_logits(self,ids,padding,positions,*,cache=None,update=False):
            past=cache or 0
            loc=positions+past+1-length
            logits=torch.full((1,len(loc),MASK+1),-70.)
            for j,i in enumerate(loc):
                logits[0,j,MASK]=200.
                logits[0,j,START]=300.
                logits[0,j,END if i==12 else 33+i]=80.
            return logits,past+ids.shape[1] if update else cache

    s=Sampler(reader(Alphabet(),'absolute',3011),'absolute',58000)
    seq=fast(Fixed(),[2]*length,s,24)
    assert seq==list(range(33,45))
    assert s.forwards<len(seq)
    assert s.decisions==13


@pytest.mark.parametrize('family',['ar','fast'])
def test_full_gpu_pilot_record_on_a_tiny_network(tiny,family):
    import json
    from research.paired_prose.run import WARMUP,KEY,generate
    from wassermark.prose_token import _unigram
    net=Qwen25(tiny,Alphabet(),family)
    mask=torch.tensor(_unigram(KEY)>0,dtype=torch.float32)
    for arm in ARMS:
        item=generate(net,WARMUP,arm,40001,mask,KEY,limit=8)
        row=json.loads(json.dumps(item,allow_nan=False))
        assert row['source']=='warmup'
        assert row['model']==family and row['arm']==arm
        assert row['tokens']==len(row['ids'])<=8


@pytest.mark.parametrize('family',['ar','fast'])
def test_length_switches_only_prompt(tiny,family):
    from research.length.generate import ARMS as CONDITIONS, KEYS, sample, clocks, paired
    import json
    net=Qwen25(tiny,Alphabet(),family)
    kgw=clocks.KGW(KEYS[2])
    tape=(clocks.Classes(net.tokenizer),clocks.secret(KEYS[2]))
    for kind in ('short','long'):
        for arm in CONDITIONS:
            item=sample(net,paired.WARMUP,kind,2,arm,tape,kgw,limit=8)
            row=json.loads(json.dumps(item,allow_nan=False))
            assert row['source']=='warmup' and row['instruction']==kind
            assert row['arm']==arm and row['model']==family
            assert row['tokens']==len(row['ids'])<=8
            assert row['seed']==97702 and row['key']==3299
