from itertools import product
import numpy as np
from research.semantic_s47.sign_rank import margins, signs, read, rank_weights


def brute(w):
    n = w.shape[-1]
    return sorted(sum(w[i] for i in s)/len(s) for s in (
        [j for j in range(n) if a[j]] for a in list(product((False,True),repeat=n))[1:]))


def test_exact_order_statistics():
    rng = np.random.default_rng(47004)
    for n in range(1,11):
        cases = np.r_[rng.normal(size=(8,n)),rng.integers(-2,3,size=(8,n))]
        full = np.asarray([brute(x) for x in cases])
        for k in range(1,min(9,2**n)):
            np.testing.assert_allclose(margins(cases,(k,))[:,0],full[:,k-1],atol=1.e-12)


def test_worst_drop_all_competitors_and_probability():
    rng = np.random.default_rng(47005)
    for n in range(3,8):
        c = rng.normal(size=n)
        u = signs(n)
        for k in range(1,4):
            radius = margins(u*c,(k,))[:,0]
            direct = (u @ c[:,None] <= u @ c).sum(axis=1)
            np.testing.assert_array_equal(radius>0,direct<=k)
            for i,key in enumerate(u):
                confidence = (k-.5)/(1<<n)
                assert (read(c,key,.5)<=confidence) == (radius[i]>0)
                if radius[i]>0:
                    for side in u:
                        assert read(c+side*(radius[i]-.00000001),key,.5)<=confidence
                    assert read(c-key*(radius[i]+.00000001),key,.5)>confidence


def test_ties_and_small_budgets():
    for n in range(1,9):
        for a in (.01,.001):
            expected = sum(k*p for k,p in rank_weights(n,a).items())/(1<<n)
            assert abs(expected-a)<1.e-12
            assert read(np.zeros(n),np.ones(n),.5)>a
