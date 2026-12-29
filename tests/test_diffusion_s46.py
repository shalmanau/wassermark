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
