"""No downloads. Match the fixed R4 detector interface and preserve Fast ordering."""
from types import SimpleNamespace
import json
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers', minversion='4.57.6')
from research.gfusion import core, cross
from research.gfusion.check import tiny
from research.ordinary_prose import run as r4
from wassermark.prose_generate import ProseWriter


class Letters:
    def encode(self,text,**kwargs):
        return SimpleNamespace(ids=[ord(c) for c in text])
    def decode(self,ids,**kwargs):
        return ''.join(chr(97+t%26) if t != 2 else '</s>' for t in ids)


def test_same_all_jobs():
    jobs = list(cross.jobs())
    assert len(set(jobs)) == len(jobs) == 48
    assert cross.questions()==[q for q,_ in r4.questions('ar4')]
    assert 'шести-девяти' in cross.task()
    for i,arm,profile in jobs:
        key,opts = r4.options(i,arm)
        reader = ProseWriter(Letters(),key,**opts)
        writer = cross.Sampler(Letters(),Letters(),i,arm,profile)
        assert writer.key==r4.KEYS[i%3] and writer.seed==364272+i
        assert writer.payload==opts['value'] and writer.bits==opts['bits']
        assert cross.native.secret(writer.key)==key
        if arm != 'plain':
            assert writer.race.uniform((42,2),101)==reader.uniform((42,2),101)


def test_repetition_and_competition():
    assert cross.competition([None,1,1,2],[.1,.3,.4,.2]) == pytest.approx(.2)
    assert cross.competition([None,None],[.6,.4])==0.
    scores = torch.linspace(-5.,1.,1024)
    recent = [945,946,947]
    modified = scores.double().numpy()
    modified[:2] = -np.inf
    ids,p = cross.distribution(modified,recent,temperature=.75,k=64,penalty=1.07)
    expected = cross.weighted_choice(p,np.random.default_rng(364272))
    s = cross.Sampler(Letters(),Letters(),0,'plain','fixed')
    s.vocab = 1024
    assert s.draw(scores,recent)==int(ids[expected])
    assert not s.cold and not s.raced
    other = cross.Sampler(Letters(),Letters(),0,'plain','cool')
    other.vocab = 1024
    other.draw(scores,[core.MASK])
    assert other.off_prefix == other.cold == 1
    assert other.eligible==0


def test_reveal_and_stopping(monkeypatch):
    net = tiny()
    def fake(net,ids,cache,*,keep=False):
        if keep:
            return None
        values = torch.zeros((1,4,96))
        values[0,1,4] = 14.
        values[0,2,2] = 20.
        values[0,3,3] = 7.
        return values
    monkeypatch.setattr(core,'block_forward',fake)
    for arm in cross.ARMS:
        for profile in cross.PROFILES:
            writer = cross.Sampler(Letters(),Letters(),0,arm,profile)
            writer.vocab,writer.mask = 95,95
            prompt = [1,7,76,80,14]
            result = core.decode(net,prompt,limit=9,block_size=4,mask=95,gamma=0,sampler=writer)
            assert result['ids']==[4] and result['eos']
            record = writer.record(0,prompt,result)
            assert record['length']==1 and record['off_prefix']==1
            assert record['cooled']==(2 if profile=='cool' else 0)
            assert json.loads(json.dumps(record,allow_nan=False))['profile']==profile
