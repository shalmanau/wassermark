"""Model-free schedule tests against the original scalar Fast procedure."""
from types import SimpleNamespace
import random

import pytest
import torch

from research.paired_prose import run as legacy
from wassermark import qwen25
from . import batch
from .batch_cost import record, together


class Synthetic:
    """Position logits based only on the current row and dynamic block contents."""
    device = torch.device('cpu')

    def __init__(self,lengths,stops,mode):
        self.lengths,self.stops,self.mode = lengths,stops,mode
        self.calls = 0

    def block_logits(self,ids,padding,positions,*,cache=None,update=False):
        self.calls += 1
        past = cache or 0
        assert past%32==ids.shape[1]%32==0 and len(self.lengths)==ids.shape[0]
        scores = torch.full((len(ids),len(positions),batch.END+1),-70.)
        scores[:,:,batch.START] = 100.  # invalid control must be suppressed for confidence
        for row,(length,stop) in enumerate(zip(self.lengths,self.stops)):
            pad = int(padding[row])
            assert pad%32==0
            fingerprint = int(ids[row,max(0,pad-past):].long().sum())%8
            for col,j in enumerate(positions.tolist()):
                pos = past-pad+j+1-length
                token = 4+(fingerprint+abs(pos))%9
                if pos==stop:
                    token = batch.END if stop%2 else batch.PAD
                sure = (self.mode=='sure' or (self.mode=='mixed' and pos%5 in (0,2,3)))
                scores[row,col,token] = 0.
                if not sure:
                    scores[row,col,1] = -.1
        return scores, (past+ids.size(1) if update else cache)


class Select:
    def __init__(self,seed):
        self.rng = random.Random(seed)
        self.n = 0
        self.rows = []
        self.prefixes = []

    def forward_done(self,device):
        self.n += 1

    def draw(self,scores,pos,prefix):
        target = int(torch.argmax(torch.cat((scores[:batch.START],scores[batch.END:batch.END+1]))))
        if target==batch.START:
            target = batch.END
        if target<batch.PAD and scores[1]>-1 and self.rng.random()<.30:
            target = 1
        self.rows.append((self.n,pos,all(t<batch.PAD for t in prefix),target))
        self.prefixes.append(tuple(prefix))
        return target


def check(lengths,stops,limit,mode):
    prompts = [[3]*n for n in lengths]
    conditions = list(zip(lengths,stops,strict=True))
    singles,serial,records = [],[],[]
    for i,(length,stop) in enumerate(conditions):
        policy = Select(143+i)
        net = Synthetic([length],[stop],mode)
        ids = legacy.fast(net,prompts[i],policy,limit)
        assert len(ids)==min(limit,stop) and net.calls==policy.n
        singles.append(ids)
        serial.append(policy)
        trace = [SimpleNamespace(forward=f,slot=j) for f,j,*_ in policy.rows]
        records.append(record(dict(prompt_tokens=length,tokens=len(ids),capped=len(ids)==limit,
                                   forwards=policy.n),trace))
    policies = [Select(143+i) for i in range(len(lengths))]
    net = Synthetic(lengths,stops,mode)
    out = batch.batched_fast(net,prompts,policies,limit,trace=True)
    assert out.ids==singles
    assert out.physical_forwards==net.calls==together(records)['exact']
    assert out.row_forwards==[x.n for x in serial]
    assert out.traces==[x.rows for x in serial]==[x.rows for x in policies]
    assert [x.prefixes for x in serial]==[x.prefixes for x in policies]
    return out


def small(monkeypatch):
    for name,value in [('PAD',19),('START',20),('END',21),('MASK',22)]:
        for dependency in (batch,legacy,qwen25):
            monkeypatch.setattr(dependency,name,value)


@pytest.mark.parametrize('mode',['mixed','sure','uncertain'])
def test_all_prompt_remainders(monkeypatch,mode):
    small(monkeypatch)
    for start in range(0,32,4):
        lengths = [32+start,65+start,194+start,99+start]
        check(lengths,[0,3,33,999],67,mode)


def test_late_end_before_unresolved_word(monkeypatch):
    small(monkeypatch)
    out = check([40,65],[2,13],18,'mixed')
    # Position 2 (PAD) has been drawn before 1, but prefix visibility decides EOS.
    assert [(p,opened) for _,p,opened,_ in out.traces[0]] == [(0,True),(2,False),(3,False),(5,False),(7,False),(1,True)]
    assert len(out.ids[0])==2


def test_default_token_space():
    check([64,63,92],[0,2,9],6,'mixed')


def test_validation():
    policy = Select(123)
    with pytest.raises(ValueError):
        batch.batched_fast(None,[[3]*65]*2,[policy,policy],8)
    with pytest.raises(ValueError):
        batch.batched_fast(None,[[3]*31],[policy],8)


def test_attention_uses_local_padding_once():
    initial = [[7]*p for p in (33,64,80,155)]
    _,past,pads,_ = qwen25.padding_plan(initial,39,'cpu')
    for t,width in ((0,past),(past,32),(past+32,32)):
        mask,pos = qwen25.attention(pads,t,width)
        for i,k in enumerate(pads.tolist()):
            single_past,single_width,skip = (t-k,width,0) if t else (0,width-k,k)
            m,p = qwen25.attention(torch.zeros(1,dtype=torch.long),single_past,single_width)
            assert not mask[i,0,skip:,:k].any()
            assert torch.equal(pos[i,skip:],p[0])
            assert torch.equal(mask[i,0,skip:,k:],m[0,0])


def test_benchmark_control(monkeypatch):
    from .batch_probe import compare_fast, compare_rows
    small(monkeypatch)

    class Universal(Synthetic):
        def block_logits(self,ids,padding,positions,*,cache=None,update=False):
            self.lengths = [63]*len(ids)
            self.stops = [7]*len(ids)
            return super().block_logits(ids,padding,positions,cache=cache,update=update)

    net = Universal([],[],'mixed')
    inputs = [[3]*63 for _ in range(5)]
    report,runs = compare_fast(net,inputs,lambda i: Select(7*i),legacy.fast,10)
    assert [t['width'] for t in report['timing']] == [1,4,4,1]
    assert all(r['same_ids']==r['same_trace']==5 for key in ('pairs','reproducible') for r in report[key])
    runs[1].steps[0][0] = (2,0,True,-7)
    assert compare_rows(*runs[:2])['rows'][0]['first_field']=='token'
    assert report['timing'][0]['physical']>report['timing'][1]['physical']
