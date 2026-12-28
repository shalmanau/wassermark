"""Both widths, author parity, lexical visibility and tiny Qwen schedulers."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers', minversion='4.57.6')
from transformers import Qwen2Config, Qwen2ForCausalLM
from research.certmark import channel, generate as control
from research.certmark import upstream as cm
from research.grounded_prose import generate as r3
from research.walsh_clock import r2s
from wassermark.qwen25 import MASK, END, START, Qwen25


class Letters:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[ord(c) for c in text])

    def decode(self, ids, **kwargs):
        return ''.join(chr(t) if 32<=t<127 else chr(97+t%26) for t in ids)


@pytest.mark.parametrize('bits',[8,16])
def test_original_filter_and_repeated_context(bits):
    assert channel.check_source() == channel.SHA256
    q = control.request(0,dict(r2s.base.WARMUP,answer='Heat.'),'raw'+str(bits))
    prompt = [151645,35,123,17]
    trial = control.Trial(Letters(),q,prompt)
    policy = r3.Temperature(trial,.75)
    ref = cm.CertMarkProcessor(format(q['payload'],f'0{bits}b'),q['parameter'],r2s.base.TEMP)
    rng = torch.Generator()
    rng.manual_seed(bits)
    for t in range(10):
        # Teacher-forced prefix deliberately repeats the same three-token context.
        prefix = ([35,123,17]*5)[:t]
        raw = torch.randn(152064,generator=rng)
        raw[START] = 100
        x = raw[:END+1].float()*policy.scale
        x[START] = -torch.inf
        scores = torch.full_like(x,-torch.inf)
        ids = (x/r2s.base.TEMP).topk(64).indices
        scores[ids] = x[ids]
        value = policy.draw(raw,t,prefix)
        expected = ref(torch.tensor([prompt+prefix]),scores[None])
        assert value == int(expected.argmax())
    assert trial.writer.repeated == 7
    assert set(trial.writer.raced) == ref.seen


@pytest.mark.parametrize('bits',[8,16])
def test_detector_exact_every_score(bits):
    key = channel.domain(3461,bits)
    assert key != channel.domain(3461,24-bits)
    reader = channel.Reader(key,bits)
    cache = {}
    for ids in ([],[9,2,4],[9,2,4,9,2,4,7],[9,2,4,8,2,4,7]):
        result = reader.evaluate(ids,12,cache=cache,verify=True)
        s,n = reader.upstream(ids)
        assert result.decision.units == n
        assert result.decision.guess == int(s.argmax())
        assert result.decision.p >= result.certificate
        if n == 0:
            assert result.decision.p == result.certificate == 1.
    assert len(cache) == 7
    previous = cache.copy()
    reader.evaluate(ids,12,cache=cache,verify=True)
    assert all(v is cache[k] for k,v in previous.items()) and len(cache) == len(previous)


def test_support_and_lexical_groups():
    tok = Letters()
    p = np.array([.25,.25,.5])
    ids = [ord(c) for c in 'AaB']
    w = channel.Writer(tok,'words',27,8,91,np.random.default_rng(38),[97,98,99])
    assert w.address([98,99]) == (99,98,99)
    assert w.address([98,99,77,55]) == (99,77,55)
    code = w.draw(p,ids,[])
    assert w.raced[(97,98,99)] == ord(chr(code).lower())
    assert w.ids('Three  blue  birds.') == w.ids('THREE! BLUE BIRDS')
    seen = dict(w.raced)
    assert w.draw(p,ids,[MASK]) in ids
    assert w.draw([1.],[ord('.')],[97]) == ord('.')
    assert w.raced == seen
    assert w.off_prefix == w.skipped == 1
    s = channel.Writer(tok,'raw',27,8,91,np.random.default_rng(38),[97])
    assert s.address([98]) == (97,98)
    c = channel.Writer(tok,'count',27,8,91,np.random.default_rng(38),[97,98,99])
    assert c.address([97,98,97]) == (97,1)
    assert len(dict(channel.events([97]*8,count=True))) == 8
    assert len(dict(channel.events([97]*8))) == 1


@pytest.mark.parametrize('family',['ar','fast'])
def test_all_active_controls_match_r3_requests(family):
    cfg = Qwen2Config(vocab_size=152064,hidden_size=8,intermediate_size=12,num_hidden_layers=1,
                      num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=2048,
                      tie_word_embeddings=False)
    cfg._attn_implementation = 'sdpa'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3311)
        net = Qwen25(Qwen2ForCausalLM(cfg).eval(),Letters(),family)
    warm = dict(r2s.base.WARMUP,answer='Heat.')
    for arm in control.ARMS:
        q = control.request(0,warm,arm)
        r = r3.request(0,warm,'local'+str(q['bits']))
        assert all(q[k] == r[k] for k in ('prompt','system','payload','seed','bits','source','key'))
        prompt = r3.initial(net.tokenizer,q)
        assert prompt == r3.initial(net.tokenizer,r)
        record = control.sample(net,q,prompt,8,.75)
        assert record['model'] == family and record['tokens'] <= 8
        assert record['arm'] == arm and record['forwards'] > 0
        assert json.loads(json.dumps(record,allow_nan=False))['source'] == 'warmup'
