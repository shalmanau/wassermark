"""Finite checks for the box optimum and the old-clock envelope."""
from itertools import product

import numpy as np
import pytest

from research.quality_s67.level import A, Box, distribution, edt, excess, fill, local_signal


def test_projection_all_thresholds_vs_integer_oracle():
    rng = np.random.default_rng(202612)
    levels = np.array([.002,.01,.04,.2,1.5])
    grid = np.array(list(product(range(9),repeat=3)))
    for _ in range(50):
        base = rng.integers(1,6,size=3)
        lower = np.array([rng.integers(int(x)+1) for x in base])
        upper = np.array([rng.integers(int(x),9) for x in base])
        candidates = grid[(grid.sum(1)==base.sum()) & (grid>=lower).all(1) & (grid<=upper).all(1)]
        opt = fill(base/16,lower/16,upper/16)
        np.testing.assert_allclose(opt.sum(),base.sum()/16,atol=1.e-14)
        assert np.all(opt>=lower/16) and np.all(opt<=upper/16)
        for c in candidates:
            margin = local_signal(opt,levels).sum(1)-local_signal(c/16,levels).sum(1)
            assert np.min(margin)>-1.e-13


def test_corner_conditions():
    assert not len(fill(np.array([]),np.array([]),np.array([])))
    p = np.array([.05,.05,.6,.25])
    lo = np.array([0.,0.,.50,.25])
    hi = np.array([.1,.2,.6,.25])
    np.testing.assert_allclose(fill(p,lo,hi),[.1,.1,.5,.25])
    np.testing.assert_allclose(fill(lo,lo,hi),lo)
    np.testing.assert_allclose(fill(hi,lo,hi),hi)
    np.testing.assert_allclose(fill(p,p,p),p)
    with pytest.raises(ValueError):
        fill(p,hi,lo)


@pytest.mark.parametrize('unbounded',[True,False])
def test_retains_frozen_aliases(unbounded):
    # ID 1 aliases editable ID 2. ID 3 is frozen in a singleton cell.
    q = np.array([.1,.2,.5,.1,.05,.05])
    w = np.array([.2,.15,.3,.1,.1,.15])
    labels = np.array([0,1,1,2,3,3])
    permitted = np.array([False,False,True,False,True,True])
    b=Box.from_rows(q,w,labels,permitted,unbounded=unbounded)
    assert list(b.cell_ids)==[1,3]
    x=q.copy()
    x[permitted]=b.lift(b.best())
    np.testing.assert_allclose(np.bincount(labels,weights=x)[b.cell_ids],b.best())
    np.testing.assert_allclose(x.sum(),1.)
    assert (x[~permitted]==q[~permitted]).all()
    if not unbounded:
        assert np.all((np.minimum(q,w)<=x)&(x<=np.maximum(q,w)))
    np.testing.assert_allclose(excess(b.best())-excess(b.p),b.max_gain([0.,0.]),atol=1.e-14)


def test_residual_bound_for_dependent_old_clocks():
    # The two old cells depend on the same random past time. The chord
    # argument uses only nonnegativity and the conditional expectation.
    q = np.array([.63,.02,.08,.27])
    w = np.array([.5,.1,.14,.26])
    labels=np.array([1,2,3,0])
    permitted=labels>0
    history=np.array([.003,.1,0.])
    for unbounded in [False,True]:
        b=Box.from_rows(q,w,labels,permitted,unbounded=unbounded)
        cap=b.max_gain(history)
        def hits(v):
            out=np.zeros_like(A)
            for t in (0.,.1,.9,3.):
                x=np.maximum(A[:,None]-t*history,0.)
                out+=(v*(1-np.exp(-x/np.maximum(v,1.e-300)))).sum(axis=1)/4.
            return out
        for x,y in product(np.linspace(0,.73,61),repeat=2):
            p=np.array([x,y,.73-x-y])
            if np.all((p>=b.low)&(p<=b.high)):
                assert np.all(hits(p)-hits(b.p)<=cap+1.e-12)


def test_edt_floor_and_monotonicity():
    assert edt([0.,-50.])==.5
    assert .5 < edt([0.,-2.]) < edt([0.,0.]) < .75
    p=distribution([4.,3.,1.],.5)
    np.testing.assert_allclose(p, np.exp([8.,6.,2.])/np.exp([8.,6.,2.]).sum())


def test_maximum_exposure_sharpens_jensen_without_changing_the_fresh_case():
    q=np.array([.1,.2,.3,.4])
    b=Box.from_rows(q,q,np.array([1,2,3,4]),np.ones(4,dtype=bool),unbounded=True)
    s=np.array([.007,.04,.05,.1])
    assert np.all(b.max_gain(s,s)<=b.max_gain(s))
    np.testing.assert_array_equal(b.max_gain(s*0,s*0),b.max_gain(s*0))
    with pytest.raises(ValueError):
        b.max_gain(s,s*2)
