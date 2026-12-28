"""Fresh semantic books. Small direct enumerations include independent priorities."""
from itertools import product
import math

import numpy as np
import pytest

from research.semantic_payload.channel import (
    averaged_rank, coefficient, cost_histogram, direct, intervals, model, tau)


def test_histogram_and_exact_priority_integration():
    costs = [[1, 0, 2], [3, 0], [1, 1]]
    all_scores = [sum(x) for x in product(*costs)]
    hist = cost_histogram(costs)
    assert hist == np.bincount(all_scores).tolist()
    ranks = list(intervals(hist))
    m = 3
    for alpha in (.001, .6, 1.):
        threshold = tau(m, alpha)
        through = [min(1., max(0., (threshold-a)/h)) if h else 0. for a, h in ranks]
        for active in set(all_scores):
            ok = refuse = 0.
            for others in product(all_scores, repeat=m-1):
                group = [active, *others]
                refuse += math.prod(1.-through[k] for k in group)
                if active == min(group):
                    ties = group.count(active)
                    ok += (1.-(1.-through[active])**ties)/ties
            den = len(all_scores)**(m-1)
            truth = averaged_rank(m, alpha, *ranks[active])
            np.testing.assert_allclose([ok/den, refuse/den], [truth.correct, truth.refuse], atol=1.e-13)


def test_erasure_sharp_constant_and_tiny_atoms():
    for m in (1, 4, 65536):
        for alpha in (1., .001):
            erased = model(5, 4, m, alpha, .75)
            assert abs(erased['correct']-alpha/m) < 1.e-12
            assert abs(erased['refuse']-(1.-alpha)) < 1.e-12
            assert abs(averaged_rank(m, alpha, 0., 1.e-200).correct-1.) < 1.e-12
    sharp = model(2, 4, 4, .25, 0.)
    assert sharp['bound'] == 1.
    assert abs(sharp['correct']-coefficient(4, .25)) < 1.e-13


def test_symmetric_model_bounds_direct_control():
    for m in (256, 65536):
        for alpha in (.001, .01):
            for e in (.05, .2):
                out = model(10, 11, m, alpha, e)
                rs = direct(10, 11, m, alpha, e, correction=True)
                assert rs['null'] <= alpha+1.e-13
                assert rs['correct'] <= out['bound']+1.e-13
                assert out['wrong'] <= alpha
                assert out['correct'] <= out['forced']+1.e-13


def test_validation():
    for row in ([], [0, None], [0, -1], [1, 2.5]):
        with pytest.raises(ValueError):
            cost_histogram([row])
    with pytest.raises(ValueError):
        averaged_rank(1, .01, .7, .4)
    with pytest.raises(ValueError):
        model(5, 2, 256, .01, .9)
