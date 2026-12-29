import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import kstest

from wassermark.competitor_rank import (
    baseline_mean,conditional_mean,fisher_observed,fisher_rank,lower_mean,
    survival,token_clocks,values)
from wassermark.local_race import LocalRace


def test_exact_mean_and_distance():
    rng = np.random.default_rng(85501)
    for m in (3,7,23):
        for q in (.002,.1,.4,.7,.999):
            r,h = rng.dirichlet(np.ones(m),size=2)
            d = .5*np.abs(r-h).sum()
            estimate = conditional_mean(q,r,h)
            knots = np.sort((1-q)*r/h)
            cuts = [0.,*knots,np.inf]
            direct = sum(quad(lambda z: 1./((q+z)*(1.+np.maximum(z*h-(1.-q)*r,0.).sum())),
                              lo,hi)[0] for lo,hi in zip(cuts[:-1],cuts[1:],strict=True))
            assert direct==pytest.approx(estimate,abs=1.e-9)
            assert lower_mean(q,d)-1.e-10<=estimate<=1.-math.log(q)+1.e-10
            assert conditional_mean(q,r,r)==pytest.approx(1.-math.log(q))
            assert 1.-survival(q,r,h,1.-q)==pytest.approx((1-q)*d/(1+(1-q)*d))


def test_extremal_examples_and_upper_tail():
    star = brentq(lambda d:(1-d)*math.log1p(d)/d-np.euler_gamma,.2,.6,xtol=1.e-15)
    assert star==pytest.approx(.331634554212314,abs=1.e-13)
    for d in (0.,.1,star,.5,.75,1.):
        r,h = [1-d,d,0.],[1-d,0.,d]
        for q in (1.e-5,.01,.1,.5,.95,.9999):
            assert conditional_mean(q,r,h)==pytest.approx(lower_mean(q,d))
            if d<=star:
                assert lower_mean(q,d)>baseline_mean(q)
            if d<=.5:
                for x in (1-q,1-q/2,1-q/8):
                    assert survival(q,r,h,x)>=1.-x**(1./q)-1.e-9
    assert lower_mean(1.e-8,.34)<baseline_mean(1.e-8)
    assert survival(.5,[.4,.6,0.],[.4,0.,.6],.99)<1.-.99**2


def test_continuous_null_and_direct_winner():
    rng = np.random.default_rng(552)
    p = np.array([.32,.23,.33,.12])
    h = np.array([.2,.25,.55])
    e = rng.exponential(size=(150000,4))
    a = (e[:,1:]/h).min(axis=1)
    for offset in (0.,1.,3.):
        z = fisher_rank(e[:,0],a,offset)
        assert kstest(z,"expon").statistic<.006
    chose = (e/p).argmin(axis=1)==0
    r = p[1:]/(1.-p[0])
    rank = a/(a+e[:,0])
    for x in (.1,.5,.8,.99):
        assert np.mean(rank[chose]>=x)==pytest.approx(survival(p[0],r,h,x),abs=.01)
    assert np.mean(fisher_rank(e[chose,0],a[chose]))==pytest.approx(
        conditional_mean(p[0],r,h),abs=.02)
    b = (e[:,1:]/r).min(axis=1)
    assert np.array_equal(chose,b/(b+e[:,0])>=1.-p[0])


def test_repeated_addresses_and_invalid_mass():
    field = LocalRace(None,bytes(32))
    ids = [42,42,42,43,42,43]
    e,a = token_clocks(field,ids,[{1:.6,2:.4}]*5+[{}])
    assert len(set(e))==6 and len(set(a[:-1]))==5
    assert values(e,a)[-1]==fisher_observed(e[-1])
    with pytest.raises(ValueError):
        token_clocks(field,[1],[{1:1.}])
    with pytest.raises(ValueError):
        token_clocks(field,[1],[{2:.3}])


def test_shrink_null_and_sharp_competitor_mean():
    from wassermark.competitor_rank import shrink

    rng = np.random.default_rng(85502)
    e,a = rng.exponential(size=(2,150000))
    for w in (.05,.2,.5):
        assert kstest(shrink(e,a,w),"expon").statistic<.006
    with pytest.raises(ValueError):
        shrink(e,a,1.)
    assert np.array_equal(shrink(e,[np.nan]*len(e)),fisher_observed(e))
    for q in (.05,.5,.95):
        s = 1.-q
        for d in (0.,.1,.5,1.):
            r,h = np.array([1.-d,d,0.]),np.array([1.-d,0.,d])
            density = lambda z: 1./(1.+np.maximum(z*h-s*r,0.).sum())**2
            val = quad(density,0.,s)[0]+quad(density,s,np.inf)[0]
            assert val==pytest.approx((1.+s)/(1.+s*d),abs=1.e-9)
