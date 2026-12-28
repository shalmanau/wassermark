from types import SimpleNamespace
import json
import numpy as np
import pytest
import torch
from research.clock_race.controls import AdjacentRace,KGW
from research.clock_race.paired import ARMS,generate,secret
from research.paired_prose.run import WARMUP,KEY
from wassermark.clock_race import Classes
from wassermark.qwen25 import Qwen25, MASK


def test_adjacent_uses_only_distinct_unordered_pair_set():
    q=AdjacentRace(bytes(32),np.random.default_rng(44))
    assert q.detect([5,2,5])==q.detect([2,5,2,5,2,5])
    assert q.detect([2])['direction']==1.
    assert q.draw([1.],[2],None)==2
    assert not q.sampler.counts
    for _ in range(3):
        q.draw([1.],[2],5)
    assert list(q.sampler.counts.values())==[3]
    assert q.detect([5,2])['energy']==pytest.approx(
         2*min(q.detect([5,2])['direction'],1-q.detect([5,2])['direction']))


def test_kgw_permutation_matches_left_time_formula():
    r=KGW(19,31)
    init=torch.Generator(device='cpu').manual_seed(19)
    prf=torch.randperm(31,generator=init)
    for a in range(31):
        init.manual_seed(int((19*prf[a])%31))
        indices=torch.randperm(31,generator=init)[:15]
        assert r.mask(a).sum()==15 and r.mask(a)[indices].all()
    assert r.detect([3,5,3])['pairs']==r.detect([3,5,3,5,3])['pairs']
    assert r.detect([3])['pairs']==1.
    x=torch.zeros(31)
    r.bias(x,4)
    assert x.sum()==30


class Alphabet:
    def encode(self,text,**kw):
        return SimpleNamespace(ids=[ord(c) for c in text])
    def decode(self,ids,**kw):
        return ''.join(chr(97+i%26) for i in ids)


@pytest.mark.parametrize('family',['ar','fast'])
def test_all_arms_through_warmup_and_serialization(family):
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(101)
    conf=Qwen2Config(vocab_size=MASK+1,hidden_size=8,intermediate_size=16,num_hidden_layers=1,
                     num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512)
    conf._attn_implementation='sdpa'
    net=Qwen25(Qwen2ForCausalLM(conf).eval(),Alphabet(),family)
    kgw=KGW(KEY)
    tape=Classes(net.tokenizer),secret(KEY)
    for arm in ARMS:
        item=generate(net,WARMUP,arm,40001,tape,kgw,limit=8)
        row=json.loads(json.dumps(item,allow_nan=False))
        assert row['source']=='warmup' and row['arm']==arm
        assert row['tokens']==len(row['ids'])<=8


def test_measure_shape_and_view_independence():
    from research.clock_race.measure import Measure, summarize
    tok=Alphabet()
    s=Measure(tok)
    text='On this planet liquid water can flow in streams and rivers.'
    ref=dict(answer='water',support=text)
    data=[]
    for arm in ARMS:
        r=dict(model='ar',source='one',arm=arm,key=KEY,seed=1,text=text,ids=tok.encode(text).ids,
               seconds=.5,sampler=.05,tokens=50,forwards=50,decisions=50,raced=20,aligned=12,
               unavailable=0,off_prefix=0,entropy=.8,capped=False,incomplete_utf8=False)
        row=s.row(r,ref)
        assert row['scores']['clean']==row['scores']['typed']
        data.append(row)
    result=summarize(data,'ar')
    assert result['metrics']['0.01']['hist']['forced']['n']==5
    assert result['quality']['hist']['aligned']==12
