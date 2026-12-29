from fractions import Fraction

import numpy as np
from scipy.optimize import minimize
import pytest

from .robust import COST, D, critical, design, frequencies, mixture, objective, profiles


def test_density_and_scores():
    counts = [0]*25
    counts[0] = 100
    assert np.array_equal(mixture(counts),np.ones(D))
    counts[8] = 100
    f = mixture(counts,bins=32)
    assert np.allclose(f,.5+16*np.diff(np.linspace(0,1,33)**4))
    scores,meta = profiles(counts)
    assert meta["criterion"]<=meta["raw_criterion"]
    for row in scores.values():
        assert min(row)==0 and max(row)==31 and np.all(row[1:]>=row[:-1])
        assert sum(frequencies(row))==D
    assert scores["G"][D//8]==1 and scores["G"][D//8-1]==0


def test_collapsed_alternative():
    f = np.array([1.01,.99])
    fit = design(f,COST)
    assert fit.criterion==0 and not fit.curve.any()
    with pytest.raises(ValueError):
        design([0,2])
    with pytest.raises(ValueError):
        critical((1,1),10,1.)


def numerical(f,c):
    """General convex epigraph solver. Fix the minimum at zero by translation."""
    n = len(f)
    def target(x):
        return objective(f,x[:n],0)+c*x[-1]
    result = minimize(target,np.zeros(n+1),method="SLSQP",
                      constraints=[dict(type="ineq",fun=lambda x:x[-1]-x[:n])],
                      bounds=[(0,None)]*(n+1),options={"ftol":1.e-12,"maxiter":500})
    assert result.success
    return result.fun


@pytest.mark.parametrize("seed",range(4))
def test_full_optimization(seed):
    rng = np.random.default_rng(seed)
    for n in (2,4,9,13):
        for c in (0.,COST,.15,.4):
            f = rng.dirichlet(np.ones(n))*n
            fit = design(f,c)
            assert abs(numerical(f,c)-fit.criterion)<2.e-8
            if fit.pressure and fit.low<fit.high:
                v = np.exp(fit.curve)
                assert abs(v.mean()-(f/v).mean())<1.e-12
                assert abs(fit.pressure-c*v.mean())<1.e-12


def test_integer_recurrence():
    rng = np.random.default_rng(520183)
    for freq in [(8,),(1,1),(3,0,1), (1024,0,3072), (1024,0,500,0,2000,572),
                 frequencies(rng.integers(0,32,size=D))]:
        brute = np.array([1],dtype=object)
        for n in range(13):
            for alpha in (.01,.001,.1,.125,.5):
                crit = critical(freq,n,alpha)
                target = sum(freq)**n*Fraction(str(alpha))
                assert sum(brute[crit:])<=target < sum(brute[crit-1:])
            brute = np.convolve(brute,np.array(freq,dtype=object))
