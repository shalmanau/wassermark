from itertools import product
from math import pi
import numpy as np
from research.semantic_s47.circle import (
    PERIOD, TAU, Sweep, addresses, length, phases, shorter, merge_scores, edited_lower_bound,
)
from research.semantic_s47.circle_null import Tail


def test_letter_normalization():
    assert length("Éж — 42, р!") == 3
    assert length("e\u0301Ж — 8р") == 3
    assert length("due \n to 25!") == 5
    assert length("due \n to 25!",words=True) == 2


def test_actual_angles_against_all_combinations():
    rng = np.random.default_rng(470034)
    for n in range(2,8):
        for k in (1,2,3,4):
            choices = np.array(list(product(range(k),repeat=n)))
            for case in range(4):
                x = rng.uniform(-TAU, TAU, (n,k))
                shifts = rng.uniform(0., TAU, (8,n))
                if case==1:
                    x[:, -1] = x[:,0]
                elif case==2:
                    x[0,:] = 0.
                    x[1:,:] = x[1:,:1] + TAU*np.arange(k)/k
                elif case==3:
                    x[:] = TAU*np.arange(k)/k
                    shifts[:4] = pi/k  # all coincide on a Voronoi boundary
                solve = Sweep(x)
                pick = solve.best(shifts)
                observed = solve.evaluate(shifts,pick)
                points = np.exp(1j*x[np.arange(n),choices])
                expected = np.max(np.abs(points @ np.exp(-1j*shifts).T),axis=0)
                np.testing.assert_allclose(observed, expected,atol=2e-10,rtol=0.)
                assert observed.min() >= solve.floor - 2e-10


def test_minimax_regular_case():
    for k in (2,3,4,8):
        for n in range(1,13):
            x = np.tile(TAU*np.arange(k)/k, (n,1))
            shifts = TAU*np.arange(n)[None,:]/(n*k)
            solve = Sweep(x)
            exact = np.sin(pi/k)/np.sin(pi/(n*k))
            np.testing.assert_allclose(solve.floor,exact)
            np.testing.assert_allclose(solve.evaluate(shifts, solve.best(shifts)),exact)


def test_scaling_and_merge_addresses():
    rng = np.random.default_rng(47)
    for n in range(5,13):
        sizes = rng.integers(10,200,size=(n,4))
        shifts = addresses(rng,80,n)
        solve = Sweep(phases(sizes))
        pick = solve.best(shifts)
        s = sizes[np.arange(n),pick]
        score = solve.evaluate(shifts,pick)
        for a in [.01, .7,1.,1.5,2.,4.]:
            scale = Sweep(phases(a*sizes))
            np.testing.assert_allclose(scale.evaluate(shifts, scale.best(shifts)),score,atol=2e-10)
            np.testing.assert_allclose(scale.evaluate(shifts,pick),score,atol=2e-10)
        pair = addresses(np.random.default_rng(28),5,n)
        p = shorter(pair)
        raw = np.random.default_rng(28).uniform(0, TAU, (5,2,n))
        np.testing.assert_allclose(p, np.c_[raw[:,0,:n//2], raw[:,1,:(n-1)//2][:,::-1]])
        for near in (True,False):
            merged = merge_scores(s,shifts,PERIOD,near)
            for i in range(n-1):
                lengths = np.delete(s,i+1,axis=1)
                lengths[:,i] += s[:,i+1]
                key = shorter(shifts) if near else shifts[:,:-1]
                np.testing.assert_allclose(merged[:,i],abs(np.exp(1j*(phases(lengths)-key)).sum(axis=1)))
        v = np.exp(1j*(phases(s)-shifts))
        floor = edited_lower_bound(v)
        assert np.all(floor>=score-2-1e-10)
        for i in range(n):
            change = v.copy()
            change[:,i] = np.exp(1j * rng.uniform(0.,TAU,len(s)))
            assert np.all(abs(change.sum(axis=1)) >= floor-1e-10)


def test_numerical_tail():
    for n in (5,9,12):
        c = Tail(n)
        d = Tail(n, order=24, cutoff=2*c.T)
        for a in (.01,.001):
            info = c.critical(a)
            radius = info["radius"]
            assert c.high(radius) <= a
            assert c.high(radius-.0001) > a
            assert abs(info["raw"]-d.raw(radius)) < info["tail_error"]+info["gl_error"]+info["guard"]
