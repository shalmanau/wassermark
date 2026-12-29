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


def test_unknown_edge_bounds_match_full_s50():
    import os
    from wassermark.lexical_pivot import Lexicon, WEIGHTS
    from wassermark.prose_generate import vocabulary
    from wassermark.word_tracks import cutoffs
    from research.word_pivots.batch import Matrix, required
    from research.word_pivots.replay import all_edges
    from . import evaluate as ev
    if not os.environ.get("WM_TOKENIZER"):
        pytest.skip("Set WM_TOKENIZER")
    lex = Lexicon(vocabulary(os.environ["WM_TOKENIZER"]))
    rng = np.random.default_rng(520193)
    for count in (0,1,7,8,9,10,20,38):
        for size in (1,3,7):
            pool = ["я","лёд","лес","лесной","лесам","язык","the"][:size]
            text = " ".join(rng.choice(pool,size=count).tolist())
            terms,edges = lex.edges(text)
            values = {e:rng.integers(1<<52,size=64) for edge in all_edges(edges) for e in edge.features()}
            out = Matrix(terms,edges,WEIGHTS["H"],values.__getitem__).evaluate(64)
            fields = {e.group:values[e.features()[0]] for e in edges}
            where,changes = ev.ranges(edges)
            u = np.asarray([fields[g] for g in where],dtype=np.int64).reshape(-1,64)
            z = np.searchsorted(cutoffs(3),u,side="right")
            fast = ev.test_scores(z,changes,count,required)
            assert np.array_equal(fast,out[:,[0,-1]])
