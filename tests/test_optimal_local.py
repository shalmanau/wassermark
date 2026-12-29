"""S15. Check attainable probabilities, intercepts and table normalization."""

from itertools import product

import numpy as np
import pytest

from research.optimal_local.coupling import (
    CONTINUOUS_LIMIT, discrete_dual, extremal, fisher_dual, gumbel_mean, slot,
    tails, threshold_plan,
)
from wassermark.walsh_clock import WEIGHTS


class Coins:
    def __init__(self, values):
        self.stream = iter(values)

    def random(self):
        return next(self.stream)


@pytest.mark.parametrize("q,beta", [
    ([1.], .85),
    ([.2, .8], .25),
    ([.03, .22, .52, .11, .12], .72),
    ([.35, .15, .15, .35], .6),
    (extremal(5, .82)[::-1], .82),
    ([.25]*4, .9),
])
def test_actual_selector_all_branches(q,beta):
    """Enumerate uniforms only by their threshold sides, and all swap coins."""
    policy = threshold_plan(q,beta)
    chances = [swap[2] for swap in policy.swaps]+[policy.probability]
    n = len(q)
    law = np.zeros(n)
    accepted = 0.
    for decisions in product([True,False],repeat=len(chances)):
        chance = np.prod([p if outcome else 1.-p for p,outcome in zip(chances,decisions)])
        if not chance:
            continue
        coins = [p*.5 if outcome else (1.+p)*.5 for p,outcome in zip(chances,decisions)]
        for flags in product([True,False],repeat=n):
            uniforms = np.where(flags,(beta+1.)*.5,beta*.5)
            k = sum(flags)
            weight = chance*beta**(n-k)*(1-beta)**k
            label = policy.choose(uniforms,Coins(coins))
            law[label] += weight
            accepted += weight*flags[label]
    np.testing.assert_allclose(law,q,atol=2.e-14,rtol=0.)
    assert accepted == pytest.approx(tails(q,beta)[1],abs=2.e-14)


@pytest.mark.parametrize("n", [1,2,5,16,64])
def test_uniform_optimal(n):
    q = np.full(n,1./n)
    beta = np.arange(1,32)/32
    g,upper = tails(q,beta)
    np.testing.assert_allclose(g,1.-beta**n,atol=1.e-14)
    np.testing.assert_allclose(g,upper,atol=1.e-14)
    m,prob = fisher_dual(q,np.zeros(n))
    assert m==pytest.approx(np.sum(1./np.arange(1,n+1)),abs=2.e-12)
    np.testing.assert_allclose(prob,q,atol=1.e-13)
    row = slot(q,WEIGHTS)
    assert row["continuous_extra"]<2.e-12 and row["discrete_extra"]<2.e-12


def test_binary_rare_class_and_shift_invariance():
    for b in (1.e-10,.017,.19,.5):
        q = np.array([1.-b,b])
        v = np.log([1.,2.*b])
        for shift in (-5.,0.,13.):
            m,prob = fisher_dual(q,v+shift)
            np.testing.assert_allclose(prob,q,atol=1.e-14)
            assert m==pytest.approx(1.+b*(1.-np.log(2.*b)),abs=1.e-13)
            assert -1.e-14 < m-gumbel_mean(q) <= CONTINUOUS_LIMIT
    q = np.array([.37,.32,.31])
    labels = [2.,3.,5.,5.]
    intercepts = np.array([2.,-3.,-1.])
    expected = np.mean([np.max(intercepts+x) for x in product(labels,repeat=3)])-q@intercepts
    assert discrete_dual(q,labels[::-1],intercepts+2.)==pytest.approx(expected)


def test_dual_gradient_by_difference():
    q = np.array([.22,.19,.08,.51])
    z = np.array([.37,.4,.5,.75])
    shift = np.eye(4)*1.e-5
    gradient = np.array([(fisher_dual(q,z+x)[0]-fisher_dual(q,z-x)[0])/2.e-5 for x in shift])
    np.testing.assert_allclose(gradient,fisher_dual(q,z)[1]-q,atol=2.e-10)


def test_pooled_table_majorization():
    cases = ([1.],[.99999,.00001],[.01,.35,.64],extremal(12,.81))
    rows = [slot(q,WEIGHTS) for q in cases]
    pmf = np.mean([row["g_pmf"] for row in rows],axis=0)
    upper = np.mean([row["envelope"] for row in rows],axis=0)
    assert np.min(np.diff(upper)*-1.)>-1.e-13
    assert np.max(np.cumsum(np.sort(pmf)[::-1])-np.cumsum(upper))<1.e-12
    assert np.min(upper)>-1.e-13 and np.sum(upper)==pytest.approx(1.)
    assert 32.*np.dot(upper,upper)>=32.*np.dot(pmf,pmf)-1.e-13


@pytest.mark.parametrize("q", [[],[0.,1.],[.5],[1.,1.],[.5,np.nan],[1.5,-.5],[[1.]]])
def test_reject_invalid_group_law(q):
    with pytest.raises(ValueError):
        threshold_plan(q,.6)


@pytest.mark.parametrize("base,alt,n", [
    ([.2,.3,.5],[.6,.1,.3],6),
    ([.005,.9,.095],[.85,.1,.05],7),
    ([.25]*4,[.25]*4,5),
])
def test_np_intervals_vs_full_product(base,alt,n):
    from research.optimal_local.readout import MESSAGES, oracle, roc
    base,alt = np.asarray(base),np.asarray(alt)
    indices = list(product(range(len(base)),repeat=n))
    raw_null = base[indices].prod(axis=1)
    raw_alt = alt[indices].prod(axis=1)
    order = np.argsort(raw_alt/raw_null)
    estimates = oracle(base,alt,n,64,[])
    for alpha,(lo,hi) in estimates.items():
        exact = roc(raw_null[order],raw_alt[order],alpha/MESSAGES)
        assert lo-1.e-9 <= exact <= hi+1.e-9


def test_fft_preserves_probability_in_extreme_cells():
    from research.optimal_local.readout import convolve,roc
    p = np.array([.01,.29,.7])
    levels = np.array([-3,-1,0])
    kernel = np.array([.01,0.,.29,.7])
    exact = np.array([1.])
    for _ in range(236):
        exact = np.convolve(exact,kernel)
    np.testing.assert_allclose(convolve(levels,p,236,[]),exact,atol=2.e-14)
    # A numerical zero at the highest score must not remove alternative mass.
    assert roc(np.array([1.,0.]),np.array([.2,.8]),1.e-4)==pytest.approx(.80002)
