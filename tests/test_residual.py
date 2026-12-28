"""Preservation by auxiliary keys conditional on one successful index."""
import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from research.prose_accumulation.residual import conditional, level, preserved, marginal
from research.prose_accumulation.residual_experiment import coupled_scores, rates


def test_repeated_directions_and_unequal_policy():
    rng = np.random.default_rng(57604)
    x = np.array([[1., 0.], [1., 0.], [-1., 0.]])
    p = np.array([.53, .35, .12])
    z = rng.normal(size=(50000, 2))@x.T
    result = preserved(x, p, z, rng)
    active = np.max(z, axis=1) >= -ndtri(level(p))
    np.testing.assert_array_equal(result.first, active)
    np.testing.assert_array_equal(result.index[active], z[active].argmax(axis=1))
    assert np.all(result.proposals[active] == 0)
    assert np.all(result.proposals[~active] > 0)
    assert abs(result.extra.mean()-3*level(p)) < .015
    assert marginal(result.index, p)['within']
    assert not marginal(z.argmax(axis=1), p)['within']


def test_conditional_keys_are_truncated_only_along_the_chosen_axis():
    rng = np.random.default_rng(39850)
    direction = np.array([.6, .8])
    x = np.broadcast_to(direction, (40000, 2))
    sample = conditional(x, .07, rng)
    rank = ndtr(-(sample@direction))/.07
    perpendicular = sample@np.array([.8, -.6])
    assert np.all((0 <= rank) & (rank <= 1))
    assert abs(rank.mean()-.5) < .01
    assert abs(perpendicular.mean()) < .02
    assert abs(perpendicular.var()-1.) < .03


def test_observed_transforms_do_not_change_real_key_on_the_source():
    x = np.array([[1., 0., 0., 0.], [-1., 0., 0., 0.]])
    y = np.vstack((x, x))
    one = coupled_scores(x, y, np.random.default_rng(15), 10000)
    two = coupled_scores(x, -y, np.random.default_rng(15), 10000)
    for left, right in zip(one[:3], two[:3], strict=True):
        np.testing.assert_array_equal(left, right)
    z, after = one[2:]
    out = rates(z.argmax(axis=1), z, after, np.ones((2, 2), dtype=bool))
    for report in out.values():
        assert len(set(report.values())) == 1


def test_capacity_condition_is_required():
    rng = np.random.default_rng(14)
    with pytest.raises(ValueError):
        preserved(np.eye(2), np.array([.02, .98]), np.zeros((1, 2)), rng, a=.05)
    with pytest.raises(ValueError):
        conditional(np.ones((10, 4)), .3, rng)
