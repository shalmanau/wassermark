from itertools import product
from math import sqrt

import numpy as np
from pytest import approx, raises

from research.bilingual_prose.optimize import at, dual
from research.bilingual_prose.reader import Reader, coordinates, split


def test_envelope_exhaustive():
    rng = np.random.default_rng(632201)
    for discrete in (False, True):
        sample = lambda: [
            rng.integers(-2,3,(k,80)).astype(float) if discrete else rng.normal(size=(k,80))
            for k in (3,4,2,5)
        ]
        a, b = sample(), sample()
        got = dual(a, b)
        exact = np.full(a[0].shape[1],-np.inf)
        for indices in product(*(range(len(row)) for row in a)):
            x = sum(row[i] for i,row in zip(indices,a))
            y = sum(row[i] for i,row in zip(indices,b))
            exact = np.maximum(exact,np.minimum(x,y)/sqrt(len(a)))
        assert (got.lower <= exact + 1e-10).all()
        assert (got.upper + 1e-10 >= exact).all()
        assert np.allclose(got.lower,np.minimum(at(a,got.choices).sum(0),at(b,got.choices).sum(0))/2)
        diff = np.stack([np.ptp(x-y,axis=0) for x,y in zip(a,b)]).max(axis=0)
        assert np.all(got.upper-got.lower <= diff/(4*sqrt(len(a))) + 1e-9)


def test_ties_endpoints_and_sharp_loss():
    x = np.array([[0,10,1,1],[1,8,2,1]],dtype=float)
    y = np.array([[1,1,10,1],[0,2,8,1]],dtype=float)
    result = dual([x],[y])
    assert np.allclose(result.lower,[0,2,2,1])
    assert np.allclose(result.upper,[.5,2,2,1])
    with raises(ValueError):
        dual([], [])
    with raises(ValueError):
        dual([x],[y[:1]])


def test_model_free_reader():
    reader = Reader(None,"word")
    assert reader.pvalue("123 !?!", 77) == 1
    assert split("а. б? в! г…") == ["а","б","в","г"]
    a = reader.score("the sky is blue. Blue sky!", 77)
    assert a == approx(reader.score("blue THE sky is the. sky blue.",77))
    assert a != approx(reader.score("sky blue. blue THE sky is the.",77))
    assert reader.score("Ёж",33) == reader.score("еж",33)
    assert reader.vector("light blue") == {"blue":approx(2**-.5),"light":approx(2**-.5)}
    assert coordinates(1,"sky",[5])[0] == coordinates(1,"sky",[3,5,8])[1]
    assert coordinates(1,"sky",[5])[0] != coordinates(2,"sky",[5])[0]
