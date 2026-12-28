from fractions import Fraction
from math import comb
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.special import rel_entr

from wassermark.clock_race import Classes
from wassermark.count_mark import CountMark,Certificate,binomial_upper
from wassermark.count_tilt import Step,TiltSampler,base_distributions,tilt
from research.robust_counts.blocks import plan,mean_increment,pair_variation,PROFILES


class Words:
    def decode(self,ids,**_):
        return ['ice',' ICE','cold','!', 'sea'][ids[0]]
    def encode(self,text,**_):
        return SimpleNamespace(ids=[['ice',' Ice','cold','!', 'sea'].index(t) for t in text.split()])
    def to_str(self):
        return 'unchecked'

def reader():
    return CountMark(Classes(Words()),bytes(32))


def test_upper_rounding():
    for d in (2,5):
        for n in (1,8,31,63):
            for h in range(n+1):
                exact=Fraction(sum(comb(n,k)*(d-1)**(n-k) for k in range(h,n+1)),d**n)
                u=binomial_upper(n,h,d)
                assert Fraction(u)>=exact
                assert Fraction(np.nextafter(u,0.))<exact


def test_retype_and_order():
    r=reader()
    t='Ice ice sea sea, cold! Sea, ice ice.'
    assert r.detect(t)==r.detect('Cold ice ICE sea SEA ice ice sea')
    assert r.detect(t)['n']==8
    assert r.detect('ice')['p']==1
    with pytest.raises(ValueError):
        Certificate(r.classes)


def test_tilt():
    for k in range(100):
        rng=np.random.default_rng(k)
        p=rng.dirichlet(np.ones(6))
        h=rng.uniform(-.2,.8,len(p))
        f,kl,l=tilt(p,h)
        assert np.isclose(p@f,1.)
        assert np.isclose(rel_entr(f*p,p).sum(),kl)
        assert 0<=kl<=.2+1.e-12
        if l<2.5:
            assert .19999<kl


def test_held_mass_and_collision():
    r=reader()
    step=Step(r.classes,[.12,.24,.14,.1,.4],[0,1,2,3,4])
    assert len(step.active)==3
    for method in ('forecast','zero','fixed','next','oracle'):
        s=TiltSampler(r,np.random.default_rng(42),{b'ice':.1},method=method)
        p,kl,lam=s.probabilities(step,base_distributions([step.mass])[0])
        assert p[3]==.1
        assert p[1]==2*p[0]
        assert np.isclose(sum(p),1)
        assert np.isclose(sum(rel_entr(p,step.p)),kl)
        s.choose(step,[1,0,0,0,0])
        assert s.counts=={b'ice':1}
        s.choose(step,[0,0,0,1,0])
        assert s.counts=={b'ice':1}


def test_future_not_current():
    s=base_distributions([{1:.3},{1:.95},{1:.4},{2:1.}])
    assert np.allclose(s[0][1][:3],[.03,.59,.38])
    assert s[2][1][0]==1
    assert s[3][2][0]==1
    for v in PROFILES.values():
        p=np.column_stack([v,1-np.asarray(v)])
        assert np.isclose(plan(p,'exact')[1][-1],pair_variation(p))
        assert mean_increment(p)<1.e-12
