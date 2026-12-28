import itertools
import math

import numpy as np
import pytest
from scipy.stats import norm

from wassermark.edges import (
    detect_edges,edge_key,edge_scores,exact,frame,greedy,mark_edges,path_z,reorder_scores
)


@pytest.mark.parametrize('n',range(2,8))
def test_exact_against_all_orders(n):
    rng=np.random.default_rng(n)
    for _ in range(3):
        scores=rng.normal(size=(n,n))
        best=exact(scores)
        raw=lambda p:scores[p[:-1],p[1:]].sum()
        assert raw(best)==pytest.approx(max(map(raw,itertools.permutations(range(n)))))
        assert raw(best)>=raw(greedy(scores))-1.e-10
        assert np.array_equal(np.sort(best),np.arange(n))


def test_frame_key_and_deletion():
    x=np.random.default_rng(42).standard_normal((12,22))
    key=edge_key(12,22)
    s=edge_scores(x,key)
    u=frame(x)
    np.testing.assert_allclose(u@u.T,np.eye(len(x)),atol=1.e-12)
    for method in ('greedy','exact'):
        order=mark_edges(x,key,method)
        np.testing.assert_allclose(reorder_scores(s,order),edge_scores(x[order],key),atol=1.e-12)
        assert detect_edges(x[order],key)==pytest.approx(norm.sf(path_z(reorder_scores(s,order))))
        assert 0<detect_edges(x[order[:9]],key)<1
        assert np.array_equal(np.sort(order),np.arange(12))


@pytest.mark.parametrize('n',[2,5,12,16])
def test_centered_statistic_and_greedy(n):
    rng=np.random.default_rng(n)
    s=rng.normal(size=(5,7,n,n))
    g=greedy(s)
    np.testing.assert_array_equal(g[...,0],0)
    shifted=s+np.eye(n)*30+8
    np.testing.assert_array_equal(g,greedy(shifted))
    np.testing.assert_allclose(path_z(shifted),path_z(s),atol=1.e-12)
    for i,j in np.ndindex(5,7):
        a=g[i,j]
        expected=s[i,j][np.ix_(a,a)]
        np.testing.assert_array_equal(expected,reorder_scores(s,g)[i,j])
        assert path_z(expected,center=False)==pytest.approx(expected.diagonal(1).sum()/math.sqrt(n-1))
        for k in range(n-1):
            assert s[i,j,a[k],a[k+1]]==np.max(s[i,j,a[k],a[k+1:]])


def test_refuse_and_input_validation():
    assert frame(np.ones((4,42))) is None
    assert mark_edges(np.eye(4)[[0,1,1,2]],np.eye(4)) is None
    assert detect_edges(np.ones((4,42)),np.eye(42))==1.
    with pytest.raises(ValueError):
        exact(np.eye(17))
    with pytest.raises(ValueError):
        path_z(np.eye(2,3))
    with pytest.raises(ValueError):
        reorder_scores(np.eye(3),[1,2,2])
    with pytest.raises(ValueError):
        edge_scores(np.eye(5),np.eye(4))
