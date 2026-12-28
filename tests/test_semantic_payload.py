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


def test_public_anchors_and_four_spelling_variants():
    from research.semantic_payload.reader import canonical, windows, vocab, costs, evidence
    names, proto = vocab()
    assert len(names) == 10 and len(set(proto)) == 110
    a = 'Assume a CHILD, at the library, solves a test.'
    b = 'assume A child  at The LIBRARY   solves A Test'
    assert canonical(a) == canonical(b)
    assert windows(a) == windows(b)
    assert windows('! ?') == []
    raw = np.eye(110)[:1]
    soft = evidence(raw)
    assert costs(soft).shape == (10, 11)
    assert costs(soft, hard=True).sum() == 100
    with pytest.raises(ValueError):
        evidence(np.ones((12, 21)))


def test_all_balanced_roles_and_separate_authors():
    from research.semantic_payload.author import A, B, plans, realise
    x = plans()
    assert x.shape == (33, 10)
    for block in np.split(x, 3):
        np.testing.assert_array_equal(np.sort(block, axis=0), np.arange(11)[:, None]+np.zeros((1, 10)))
    for style, bank in zip(('A', 'B'), (A, B), strict=True):
        assert len(bank) == 10 and all(len(set(row)) == 11 for row in bank)
        assert all('\n' not in realise(row, style) for row in x)


def test_rs_corrects_all_changes_up_to_the_guaranteed_radius():
    from research.semantic_payload.books import conditional, decode, board, dimension, winner
    rng = np.random.default_rng(31241)
    plan = rng.integers(11, size=10)
    for bits in (8, 16):
        active, books = conditional(bits, 31360, 2, plan)
        for book in books.values():
            np.testing.assert_array_equal(book.symbols[active], plan)
        # Compare with every possible rival, then verify the decoder at the radius.
        distances = np.sum(books['rs'].symbols != plan, axis=1)
        assert np.count_nonzero(distances == 0) == 1
        radius = (10-dimension(bits))//2
        assert np.min(distances[distances > 0]) >= 2*radius+1
        noisy = plan.copy()
        noisy[:radius] = (noisy[:radius]+5) % 11
        grid = board((np.arange(11)[None, :] != noisy[:, None]).astype(int))
        assert winner(grid, books['rs']) == (active, radius)
        assert decode(grid, books['rs'], 'rs')[0] == active
        grid = board((np.arange(11)[None, :] != plan[:, None]).astype(int))
        for mode, book in books.items():
            idx, p = decode(grid, book, mode)
            assert idx == active and p < .001


def test_fresh_score_rank_convolution_agrees_with_analytic_threshold():
    from research.semantic_payload.books import conditional, decode, board, rs_probability
    p = np.arange(10)
    grid = board((np.arange(11)[None, :] != p[:, None]).astype(int))
    active, books = conditional(16, 40, 0, p)
    for mode in ('soft', 'rs', 'rs_soft', 'direct'):
        book = books[mode]
        j, pv = decode(grid, book, mode)
        assert j == active
        single = book.uniforms[j]/11**10
        if mode == 'soft':
            expected = -math.expm1(book.m*math.log1p(-single))
        elif mode == 'direct':
            expected = book.m/11**10
        else:
            expected = single*book.m
        assert abs(pv-expected) < 1.e-14
    assert rs_probability(16, .01, 3) == 0.
    assert 0. < rs_probability(16, .01, 2) < 1.
