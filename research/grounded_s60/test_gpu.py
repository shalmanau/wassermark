"""S60 sampler tests without weights or accelerators."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

torch=pytest.importorskip("torch")
pytest.importorskip("transformers")
from tokenizers import Tokenizer,models
from research.grounded_s60 import gpu,bundle
from research.grounded_s60.items import HERE, jobs
from research.live_trial_s55.generate import Trial, PAD


class Net:
    """Concentrate on either of two real vocabulary entries or stop on schedule."""
    def __init__(self,family):
        self.family=family
        self.calls=0
        self.tokenizer=Tokenizer(models.WordLevel({"[UNK]":0,"x":1},unk_token="[UNK]"))
        self.device=torch.device('cpu')
        self.model=self
        self.config=SimpleNamespace(max_position_embeddings=8192)

    def __call__(self,**kw):
        self.calls+=1
        x=kw['input_ids']
        z=torch.full((x.size(0),1,PAD+3), -50.)
        z[:,:,0]=2.
        z[:,:,1]=3.
        if self.family=='ar4':
            assert kw['attention_mask'].shape==kw['position_ids'].shape or x.size(1)==1
            if self.calls==2:
                z[0,0,PAD]=50.
        return SimpleNamespace(logits=z,past_key_values=None)

    def block_logits(self,ids,pads,slots,**kw):
        self.calls+=1
        z=torch.full((1,len(slots),PAD+3),-50.)
        z[:,:,0]=2.
        z[:,:,1]=3.
        z[0,::2,1]=50.
        return z,None


@pytest.fixture(autouse=True)
def threads():
    t=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(t)


def test_packet():
    for stage,n in (('gate',32),('compare',48)):
        for mode,subset in [('ar4','ru,en'),('paired','ar,fast')]:
            cfg=bundle.configuration(mode,stage,subset)
            rows=gpu.check(HERE/(stage+'.jsonl'),cfg["args"][3],stage)
            assert len(rows)==n and len({(x['id'],x["seed"],x["lang"]) for x in rows})==8
            for lang in ("en","ru"):
                for i in range(1,5):
                    group=[r for r in rows if r['lang']==lang and r['id']==i]
                    assert len({r['prompt'] for r in group})==2
                    assert len({r['key'] for r in group})==1
                    assert len({r['seed'] for r in group})==1
    with pytest.raises(ValueError):
        gpu.check(HERE/'gate.jsonl','wrong','gate')


def test_mixed_batch():
    net=Net('ar4')
    todo=list(jobs('gate'))[:4]
    policies=[Trial(net.tokenizer,r) for r in todo]
    prefixes=[[1],[0,1],[1,1,1],[0]]
    out=gpu.batch(net,prefixes,policies,net.device,5)
    assert list(map(len,out))==[1,5,5,5]
    assert [r.forward for r in policies]==[2,5,5,5]
    for i,r in enumerate(todo):
        alone=Trial(net.tokenizer,r)
        tokens=[]
        net2=Net('ar4' if i==0 else 'ar')
        for t in range(5):
            s=net2(input_ids=torch.tensor([[0]]),attention_mask=torch.tensor([[1]]),
                   position_ids=torch.tensor([[0]])).logits[0,0]
            x=alone.draw(s,t,tokens)
            if x>=PAD:
                break
            tokens.append(x)
        assert tokens==out[i]


@pytest.mark.parametrize('name',('ar','fast'))
def test_two_families(tmp_path,monkeypatch,name):
    driver=gpu.driver
    net=Net(name)
    monkeypatch.setattr(driver,'load',lambda *a:(net,net,{}))
    monkeypatch.setattr(driver,'cache_check',lambda *a:None)
    monkeypatch.setattr(driver,'statistics',lambda *a:[])
    monkeypatch.setattr(driver,'sample',gpu.sample)
    dataset=list(jobs('gate'))[:4]
    driver.one_model(name,dataset,tmp_path,tmp_path,[],dict(models={},limit=14,temp=.75),time.perf_counter())
    ans=[json.loads(s) for s in (tmp_path/(name+'.jsonl')).read_text().splitlines()]
    assert len(ans)==4
    for row,job in zip(ans,dataset,strict=True):
        assert row['arm']==job['arm'] and row['seed']==job['seed'] and row['source']==job['source']
        assert row['model']==name and row['decisions']==14 and row['tokens']==14
        assert net.tokenizer.decode(row['ids'],skip_special_tokens=False)==row['text']
