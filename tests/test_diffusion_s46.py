"""Small independent checks for the S46 research reader."""

import itertools
from math import exp
import os

import numpy as np
import pytest
from scipy.special import gammaincc

from research.diffusion_s46.payload import Difference
from research.diffusion_s46.reader import contrast_tail, evaluate, layout
from research.diffusion_s46.train import forecast, learn, tokenizer
from wassermark.walsh_clock import WEIGHTS
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace


def test_difference_gamma():
    points = np.array([-3., -.3, 0., 1., 16.])
    # Difference of two unit-rate exponentials has a centered Laplace law.
    want = np.where(points >= 0, np.exp(-points)/2, 1.-np.exp(points)/2)
    np.testing.assert_allclose(contrast_tail(1,1,points), want)
    np.testing.assert_allclose(contrast_tail(1,0,points),np.minimum(1.,np.exp(-points)))
    np.testing.assert_allclose(contrast_tail(0,0,points),points<=0)
    # Integrate the conditional gamma tail against Exp(1) analytically.
    assert contrast_tail(2,1,2.) == pytest.approx((.75+1.)*exp(-2.))
    assert contrast_tail(0,1,-1.) == pytest.approx(1.-exp(-1.))


def test_difference_weights():
    law = Difference()
    for k,j in [(0,0),(0,1),(1,0),(1,1),(2,1),(1,2)]:
        vals = np.array([sum(v[:k])-sum(v[k:]) for v in itertools.product(WEIGHTS,repeat=k+j)])
        for cutoff in (-80,-33,-2,-1,0,1,5,11,45,65,66,67,140):
            assert law.sf(k,j,cutoff) == np.mean(vals >= cutoff)


def test_forecast_does_not_peek():
    table = {"a":[9,[[1,8]]],"b a":[8,[[4,4],[8,3]]]}
    assert forecast(table, ["a","b"], 1)==forecast(table,["a"],1)==(((1,8/13),),1)
    assert forecast(table,["b","a","a"],2) == (((4,4/12),(8,3/12)),None)
    assert forecast(table,["a"],0) == ((),None)


@pytest.mark.skipif("WM_TOKENIZER" not in os.environ, reason="external Qwen tokenizer")
def test_lexical_projection():
    tok = tokenizer(os.environ["WM_TOKENIZER"])
    race = TrackRace(tok,bytes(32))
    reader = TrackReader(race,mode="rim1")
    training = ["a school fish"]*8 + ["the school of"]*10
    table = learn(training,tok)
    # No transition from the end of one record to the start of the next.
    assert "fish" not in table and "of" not in table
    text = "А что же, the school of fish is a school of unusual fish."
    x = layout(race,table,text)
    assert x.correct >= 1 and len(x.negatives) >= 1
    assert len(x.cells) == len(set(x.cells))
    u = np.array([race.uniform(a,t) for a,t in x.cells])
    row = evaluate(x,u[:,None])[0]
    assert row[0] == reader.detect(text)
    assert row[1] == pytest.approx(gammaincc(x.n,-np.log1p(-u[:x.n]).sum()))
    assert np.all((row>=0.) & (row<=1.))


def test_conditional_joint_lottery():
    from research.diffusion_s46.trace import Race, conditional
    rng = np.random.default_rng(887)
    n = 16000
    trial = Race(7,12,{4:.1,12:.2,32:.7})
    e = conditional(rng,trial,[4,12,32,55],n)
    times = np.stack([e[4]/.1,e[12]/.2,e[32]/.7])
    assert np.all(np.argmin(times,axis=0)==1)
    residual = np.stack([times[1],e[4]-.1*times[1],e[32]-.7*times[1],e[55]])
    np.testing.assert_allclose(residual.mean(1),1.,atol=.04)
    np.testing.assert_allclose(np.corrcoef(residual),np.eye(4),atol=.04)


def test_conditional_gates():
    from research.diffusion_s46.trace import Step, project
    def trial(i,j,opened=True):
        return Step(i,opened,np.array([.3,.3,.2,.2]),j,[70,71,72,73],1,.3)
    steps = [trial(0,0),trial(2,2,False),trial(1,2),trial(3,3),trial(4,1)]
    def projector(ids,tokens):
        return ((1,0) if len(ids)<4 else (2,1)),([None,3,3,5] if len(ids)<4 else [None,3,3,3])
    used, counters = project(steps,[70,72,72,73,71],projector)
    assert counters["spent"] == counters["hidden"] == counters["invisible"] == counters["single"] == 1
    assert used[(1,0)].target == 3 and used[(1,0)].probs == pytest.approx({3:5/7,5:2/7})


def test_trace_order(tmp_path):
    from research.diffusion_s46.trace import END, steps
    path = tmp_path/"a.npz"
    ids = np.tile(np.arange(64),(4,1))
    ids[-1,0] = END
    data = dict(slot=[0,2,1,3],ids=ids,chosen=[0,0,0,END],
                logits=np.tile(-np.arange(64)*100.,(4,1)),
                forward=np.array([1,1,2,3]),confidence=np.ones(4),
                open=[True,False,True,True])
    answer = dict(model="fast",seed=144,decisions=4,tokens=3,ids=[0]*3,capped=False)
    np.savez(path,**data)
    assert [s.slot for s in steps(path,answer)] == [0,2,1,3]
    data["open"][1] = True
    np.savez(path,**data)
    with pytest.raises(ValueError,match="visibility"):
        steps(path,answer)


@pytest.mark.skipif("WM_TOKENIZER" not in os.environ, reason="external Qwen tokenizer")
def test_coupled_prefix():
    from research.diffusion_s46.trace import Race, compare, draw
    race = TrackRace(tokenizer(os.environ["WM_TOKENIZER"]),bytes(32))
    text = "Some animals move in groups and find food with other animals."
    sample = layout(race,{},text)
    used = {a:Race(i,t,{t:.5,t+1:.5}) for i,(a,t) in enumerate(sample.cells)}
    states = draw(sample,used,np.random.default_rng(9177),64)
    short = layout(race,{},text,9)
    result = compare(short,sample,states)
    assert result["aligned"]==7 and result["known_bits"]==pytest.approx(7)
    assert result["counts"]["known_full"] == [64,0]
    assert result["counts"]["exp"] == result["counts"]["known_exp"]
