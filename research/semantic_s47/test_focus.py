from math import comb, log
import numpy as np
from scipy.special import gammainc, gammaincinv

from research.semantic_s47.focus_stats import (choices, convolution, counts, pair_geometry,
                                               projected, sample_article)


def test_fisher_known_exact_laws():
    for n in (1, 6, 9):
        for alpha in (.001,.01,.5):
            q = gammaincinv(n, alpha)
            perfect = 2**n*sum((-1)**j * comb(n,j) * .5**j *
                               gammainc(n, max(0.,q-j*log(2.))) for j in range(n+1))
            for rho, expected in ((0,alpha),(1/np.sqrt(2),gammainc(n,2*q)),(1,perfect)):
                lo, hi = convolution(np.full((n,2),rho),alpha,bins=2048)
                assert lo-1e-10 <= expected <= hi+1e-10


def test_normalization_and_neutral_projections():
    for test in ("fisher","normal"):
        for n in (6,9):
            corr = np.tile([.67,-.67],(n,1))
            lo,hi = convolution(corr,.01,test,bins=8192)
            assert lo < .01 < hi
            lo,hi = convolution(corr,.001,test,bins=8192)
            assert lo < .001 < hi


def test_two_candidate_geometry_and_duplicate():
    sample = np.zeros((2,2,2,2))
    sample[:,0,0] = [1.,0.]
    sample[:,1,0] = [-1.,0.]
    sample[:,0,1] = [.6,.8]
    sample[:,1,1] = [.8,-.6]
    sample[1,1,0] = sample[1,0,0]
    g = pair_geometry(sample)
    np.testing.assert_allclose(g["r"][0,1],[.6,-.8])
    np.testing.assert_allclose(g["r"][1],0.)
    assert np.isclose(g["r"][0,1].mean(),-.1)


def test_projection_law_and_score_against_independent_direct_sampling():
    rng = np.random.default_rng(2027)
    v = rng.normal(size=(6,4,2,3,14))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    v[:,1] = -v[:,0]
    v[:,0,1] = v[:,0,0]
    v[:,1] = -v[:,0]
    z = projected(v,rng,5000)
    np.testing.assert_allclose(z[:,:,0],-z[:,:,1],atol=1e-6)
    cov = np.cov(z[0].reshape(len(z[0]),-1).T)
    u = v[0].reshape(24,-1)
    np.testing.assert_allclose(cov,u@u.T,atol=.09)
    ids, geom = choices(v)
    trials = 8192
    sim = sample_article(v,0,ids,geom,seeds=(2027,),draws=trials,lengths=(6,))
    keys = rng.normal(size=(6,trials,14))
    raw = np.abs(np.einsum("ntd,nd->nt",keys,v[:,0,0,0]))
    model = counts(np.repeat(raw[...,None],2,axis=-1),lengths=(6,))
    assert np.array_equal(sim[0,0],sim[0,5])
    np.testing.assert_allclose(sim[0,0]/trials, model/trials, atol=.035)
