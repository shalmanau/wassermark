"""Small exact checks for the balanced two-response channel."""
import numpy as np
from research.choice_payload.pair import (READ, SIGNS, Direction, choose, integrate,
                                          laws, planes, read, sign, split)
from research.choice_payload.pilot import bootstrap, frequencies


def test_transport_enumeration():
    assert len(SIGNS) == 90
    assert np.all(SIGNS.sum(-1) == 0) and np.all(SIGNS.sum(-2) == 0)
    rng = np.random.default_rng(42)
    q = rng.normal(size=(8, 4, 4))
    p = split(q, True)
    for i, t in enumerate(q):
        attained = ((16*p[i, 1]-1)*t).sum()
        assert np.isclose(attained, max((t*s).sum() for s in SIGNS))


def test_independent_observer_and_averaging():
    vectors = np.random.default_rng(119).normal(size=(2, 4, 8))
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    valid = np.ones((2, 4), dtype=bool)
    direction = Direction.from_seed(667, 8)
    projections = planes(vectors[None], direction)
    score = projections['bilinear']
    sender = laws(projections, valid[None])
    result = integrate(sender['proposed'], score, valid[None], valid[None])
    total = 0.
    for i, j in np.ndindex(4, 4):
        observed = np.stack((vectors[0, i], vectors[1, j]))
        b = read(observed, [True, True], direction)
        assert 2*b-1 == sign(score[0, i, j])
        total += sender['proposed'][0, b, i, j] / 2
    assert np.isclose(total, result['success'][0])
    rng = np.random.default_rng(17)
    for b in (0, 1):
        i, j = choose(vectors, valid, b, direction, rng)
        assert sender['proposed'][0, b, i, j] == .125


def test_blank_and_duplicate_candidates():
    vectors = np.ones((3, 2, 4, 8))
    valid = np.ones((3, 2, 4), dtype=bool)
    valid[0, 1] = False
    valid[1, 0, 1:3] = False
    valid[2] = False
    projections = planes(vectors, Direction.from_seed(55, 8))
    for arm, p in laws(projections, valid).items():
        result = integrate(p, projections[READ[arm]], valid, valid)
        assert np.allclose(result['erased'], [1., 0. if arm.startswith('max_') else .5, 1.])
        assert result['success'][0] == result['success'][2] == 0.
        assert np.isclose(result['success'][1], .5 if arm.startswith(('max_', 'free')) else .25)
    assert read(vectors[0, :, 0], [False, True], Direction.from_seed(55, 8)) is None


def test_same_indices_bootstrap():
    x = np.zeros((32, 60)) + .125
    d = bootstrap(x, frequencies(60, 791201), frequencies(32, 791202))
    assert np.allclose(d['pairs95'], .125)
    assert np.allclose(d['both95'], .125)
