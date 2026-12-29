from itertools import combinations

import numpy as np
from scipy.special import ndtr
from scipy.stats.contingency import association

from research.segment_projection.kernel import (
    Batch, dense, full, harmonics, offsets, orbit, overlap, points, read, rho
)


def test_points_and_reader():
    assert points([3,5],4)==(0,2,4)
    assert points([12,20],4)==(0,2,4)
    assert points([1,1000,1]) is None
    assert points([9,0,20]) is None
    g=np.random.default_rng(591).normal(size=(17,17))
    assert read('Hello.',g)==1.
    assert read('One. Two. 34!',g)==1.
    assert abs(read('Ааа. Hello? R.',g)-
               ndtr(-np.sum(g*dense(points([3,5,1],17)))))<1.e-12


def test_overlap_tschuprow_and_centering():
    a=(0,2,8,11)
    b=(0,1,5,6,11)
    m=np.array([[max(0,min(i,j)-max(k,l)) for l,j in zip(b,b[1:])]
                for k,i in zip(a,a[1:])])
    assert abs(rho(a,b,'constant')-association(m,method='tschuprow')**2)<1.e-12
    assert abs(overlap(a,b)-np.trace(full(a)@full(b)))<1.e-12
    for cuts in (a,b):
        p=full(cuts)
        c=orbit(cuts)[offsets(11)]
        np.testing.assert_allclose(c,np.mean([np.roll(p,(k,k),(0,1)) for k in range(11)],axis=0))
        assert abs(np.sum((p-c)*c))<1.e-12
    for mode in ('constant','residual'):
        assert abs(np.sum(dense(a,mode)*dense(b,mode))-rho(a,b,mode))<1.e-12


def test_split_rank_and_exact_residual_correlation():
    size=11
    for starts in combinations(range(1,size),3):
        a=(0,*starts,size)
        p=full(a)
        c=orbit(a)[offsets(size)]
        s=np.linalg.norm(p-c)
        for k in range(1,size):
            if k in starts:
                continue
            d=tuple(sorted(a+(k,)))
            delta=full(d)-p
            assert np.linalg.matrix_rank(delta)==1
            np.testing.assert_allclose(delta@delta,delta,atol=1.e-12)
            assert abs(rho(a,d,'constant')-np.sqrt(3/4))<1.e-12
            r=np.sum((orbit(d)-orbit(a))**2)*size
            h=np.sum(c*delta)
            predicted=(s*s-h)/(s*np.sqrt(s*s+1-r-2*h))
            assert abs(rho(a,d)-predicted)<1.e-12
            if s>1:
                assert rho(a,d)>=np.sqrt(1-1/s**2)-1.e-12


def test_shared_key_bulk_and_dense_agree():
    rng=np.random.default_rng(593)
    paths=[(0,1,4,8,15),(0,2,13,15),(0,2,3,7,10,14,15)]
    batch=Batch(paths)
    keys=rng.normal(size=(64,15,15))
    raw,pure=batch.score(keys)
    for i,cut in enumerate(paths):
        for mode,values in (('constant',raw),('residual',pure)):
            np.testing.assert_allclose((keys*dense(cut,mode)).sum(axis=(1,2)),values[:,i],atol=1.e-12)
        np.testing.assert_allclose(harmonics(cut),batch.wave[i])


def test_null_over_fresh_keys_and_degenerate_refusal():
    rng=np.random.default_rng(597)
    keys=rng.normal(size=(12000,8,8))
    raw,pure=Batch([(0,2,5,6,8),tuple(range(9))]).score(keys)
    assert not pure[:,1].any()
    assert read('A. B. C. D. E. F. G. H.',keys[0])==1.
    for values in (raw[:,0],pure[:,0]):
        assert abs(values.mean())<.05
        assert abs(values.std()-1)<.05
        assert .006<(values>2.326347874).mean()<.014


def test_shift_residual_lower_bound_including_large_intervals():
    for b in range(3,14):
        for n in range(2,min(b,6)+1):
            for mids in combinations(range(1,b),n-1):
                cuts=(0,*mids,b)
                widths=np.diff(cuts)
                h=max(0.,2.-b/max(widths))
                r=np.sum(1./widths)/b
                lower=n*(1.-r)/3+h*(2*n-4+h+r)/3
                residual=n-b*np.sum(orbit(cuts)**2)
                assert residual>=lower-1.e-10
                if max(widths)==min(widths):
                    assert abs(residual-lower)<1.e-10
