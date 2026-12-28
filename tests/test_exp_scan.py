"""Check the closed-form scan probability against independent path enumeration."""
from itertools import combinations
from math import comb
import numpy as np
import pytest
from scipy.special import gammaincc
from scipy.stats import poisson

from wassermark.exp_scan import grid, peak_sums, scan_sf


def count(a,b,m):
    good=0
    for steps in combinations(range(a+b),a):
        level=b
        for i in range(a+b):
            level += 1 if i in steps else -1
            if level < m-1:
                break
        else:
            good+=1
    return good


@pytest.mark.parametrize('m',[1,2,3,4])
def test_reflection_principle_direct_count(m):
    for a in range(m,m+4):
        for b in range(m,m+4):
            reflected=comb(a+b,m-2) if m>=2 else 0
            assert count(a,b,m) == comb(a+b,a)-reflected


@pytest.mark.parametrize('m',[1,2,3,6,9,20])
def test_closed_form_matches_double_sum_and_union_bound(m):
    for t in (m/2, m, m+np.sqrt(m)*3):
        hi=int(poisson.ppf(1-1.e-14,t))+2
        q=poisson.pmf(np.arange(hi),t)
        passage=sum(q[a]*q[b]*(1-(comb(a+b,m-2)/comb(a+b,a) if m>=2 else 0.))
                    for a in range(m,hi) for b in range(m,hi))
        assert np.isclose(1-float(scan_sf(m,t)),passage,atol=2.e-12,rtol=0.)
    z=np.linspace(0,4*m+20,200)
    p=scan_sf(m,z)
    assert np.all(np.diff(p)<=1.e-13)
    assert np.all(p<=gammaincc(m,z)*(m+1)+1.e-13)
    assert np.all(p>=gammaincc(m,z)-1.e-13)


def test_reference_windows_and_mass():
    a,b=np.random.default_rng(2003).exponential(size=(2,41,20))
    direct=np.column_stack([a[:,:i].sum(1)+b[:,i:].sum(1) for i in range(21)])
    np.testing.assert_allclose(peak_sums(a,b),direct.max(1))
    np.testing.assert_allclose(peak_sums(a,a),a.sum(1))
    assert np.isclose(sum(w for d,w in grid(6)),1.)
    assert scan_sf(2,0.)==1 and scan_sf(20,np.inf)==0.
