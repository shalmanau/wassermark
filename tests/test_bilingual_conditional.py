from math import pi

import numpy as np
from pytest import approx
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

from research.bilingual_prose.conditional import (marginal, paired_tail, standard_pair, subspace)
from research.bilingual_prose.conditional_sanity import simulate


def test_s20d_gaussian_formula():
    for rho in (-.99,-.75,-.1,0.,.1,.8,.99):
        for x,y in ((.1,.9),(.9,-1.2),(1.,1.),(-2.,-2.),(3.,.1)):
            def integrand(u):
                return np.exp(-.5*u*u)/np.sqrt(2*pi)*ndtr((rho*u-y)/np.sqrt(1.-rho**2))
            exact = quad(integrand,x,np.inf,epsabs=1e-13,epsrel=1e-13)[0]
            assert float(standard_pair(x,y,rho)) == approx(exact,abs=1.e-10)
    assert float(standard_pair(1.,2.,1.)) == approx(ndtr(-2.))
    assert float(standard_pair(-1.,0.,-1.)) == approx(ndtr(1.)-.5)
    assert float(marginal(2.,2.,0.)) == 1.
    assert float(paired_tail(2.,3.,0.,3.,1.,0.)) == approx(ndtr(1.))
    assert float(paired_tail(2.,0.,0.,3.,1.,0.)) == 0.


def test_s20d_cap_edges_and_antipodes():
    alpha = .01
    c = -ndtri(alpha)
    for m in (1,2,7,160):
        q = -ndtri(1/m)
        assert m*float(standard_pair(q,c,0.)) == approx(alpha)
        assert m*float(standard_pair(q,c,1.)) == approx(min(m*alpha,1.))
    for delta in (.1,.5,.9):
        def integrand(z):
            return 2*np.exp(-.5*z*z)/np.sqrt(2*pi)*ndtr((delta*z-c)/np.sqrt(1.-delta**2))
        exact = quad(integrand,0.,np.inf)[0]
        assert 2*float(standard_pair(0.,c,delta)) == approx(exact,abs=1.e-10)


def test_s20d_synthetic_and_rank_zero():
    e = np.eye(4)
    part = [e[:1],e[1:2]]
    active = subspace([(part,part)])
    assert len(active.basis)==0
    assert np.allclose(active.project(e),0.)
    assert simulate(2048)["mismatches"] == 0


def test_s20d_protected_arithmetic():
    from research.bilingual_prose.conditional_editor import enlarged,unstable
    order1 = {"a":.8,"b":.6}
    order2 = {"b":.6,"a":.8}
    first = [[order1,order2],[{"c":1.},{"d":1.}]]
    other = [[order1,order1],[{"c":1.},{"d":1.}]]
    features = {"example":[first,other]}
    fixed = unstable(features)
    assert fixed == {0}
    columns = {(0,"a"):0,(0,"b"):1,(1,"c"):2,(1,"d"):3}
    first = [np.array([[.8,.6,0.,0.],[.8,.6,0.,0.]]),np.eye(4)[2:]]
    active,kept = enlarged({"example":[first,first]},columns,fixed)
    assert kept.tolist() == [True,True,False,False]
    assert len(active.basis) == 3
    assert np.allclose(active.project(np.eye(4))[:2], np.eye(4)[:2])
