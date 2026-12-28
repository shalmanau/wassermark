"""Independent finite examples for the narrow-band objective and controls."""

from itertools import product

import numpy as np
import pytest
from scipy.stats import chi2, norm

from wassermark.dispersion import (
    METHODS,
    analytic_pvalue,
    key_for,
    minimum_dispersion,
    score,
    select,
    span_energy,
)


def brute_variance(z):
    n, k = z.shape
    options = np.array(list(product(range(k), repeat=n)))
    return np.var(z[np.arange(n), options], axis=1).min()


def normalized(rng, shape):
    x = rng.normal(size=shape)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_exact_sweep_matches_exhaustive_search_with_ties():
    # 729 grids, all binary choices with n=3 for values in {-1, 0, 1}.
    for values in product((-1.0, 0.0, 1.0), repeat=6):
        z = np.reshape(values, (3, 2))
        chosen = minimum_dispersion(z)
        assert np.var(z[np.arange(3), chosen]) == pytest.approx(brute_variance(z))


def test_exact_sweep_continuous_and_translated():
    rng = np.random.default_rng(7630)
    for n, k in ((1, 4), (6, 1), (4, 3), (6, 4)):
        for _ in range(25):
            z = rng.normal(size=(n, k))
            chosen = minimum_dispersion(z)
            assert np.var(z[np.arange(n), chosen]) == pytest.approx(brute_variance(z))
            np.testing.assert_array_equal(chosen, minimum_dispersion(z + 784.0))


def test_projection_pseudoinverse_and_invariances():
    rng = np.random.default_rng(82)
    x = normalized(rng, (7, 40))
    g = rng.normal(size=40)
    y = x - x.mean(axis=0)
    q = float((y @ g) @ np.linalg.pinv(y @ y.T) @ (y @ g))
    energy, rank = span_energy(x, g)
    assert rank == 6 and energy == pytest.approx(q)
    assert analytic_pvalue(x, g) == pytest.approx(chi2.cdf(q, rank))
    permuted = x[rng.permutation(len(x))] + rng.normal(size=40)
    assert score(x, g) == pytest.approx(score(permuted, g))
    assert score(x, g) == pytest.approx(score(np.vstack((x, x[0])), g))
    assert score(x, g) == pytest.approx(score(3.0 * x, g))
    assert score(x, g, "raw_energy") == pytest.approx(-np.sum((y @ g)**2) / np.sum(y**2))


def test_zero_rank_has_no_signal():
    x = np.tile([0.3, 0.4, 0.5], (12, 1))
    g = [1.0, -0.5, 0.5]
    assert span_energy(x, g) == (0, 0)
    assert score(x, g) == 0
    assert analytic_pvalue(x[:1], g) == 1
    assert analytic_pvalue(x[:1], g, "innovation") < 1


def test_semfield_selection_and_polarity():
    x = np.asarray([[[-1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [-1.0, 0.0]]])
    g = np.asarray([2.0, 0.5])
    np.testing.assert_array_equal(select(x, g, "semfield"), [1, 0])
    np.testing.assert_array_equal(select(x, g, "semfield_pl"), [0, 1])
    assert analytic_pvalue(x[:, 0], g, "semfield") == pytest.approx(norm.sf(-1.5 / np.sqrt(2)))
    assert analytic_pvalue(x[:, 0], g, "semfield_pl") == pytest.approx(
        2 * norm.sf(1.5 / np.sqrt(2))
    )
    assert analytic_pvalue(x[:, 0], g, "innovation") == pytest.approx(chi2.sf(4.25, 2))


def test_trait_selector_finds_maximum_absolute_aggregate():
    rng = np.random.default_rng(81)
    x = normalized(rng, (4, 3, 12))
    g = key_for(2, 12, 4, "trait_pos")
    choices = select(x, g, "trait_pos")
    options = list(product(range(3), repeat=4))
    z = np.einsum("lkd,ld->lk", x, g)
    assert abs(z[np.arange(4), choices].sum()) == pytest.approx(
        max(abs(z[np.arange(4), option].sum()) for option in options)
    )


@pytest.mark.parametrize("method", METHODS)
def test_all_methods_are_well_defined(method):
    rng = np.random.default_rng(42)
    x = normalized(rng, (12, 4, 96))
    g = key_for(42, 96, 12, method)
    selected = select(x, g, method)
    assert selected.shape == (12,)
    assert 0 <= selected.min() <= selected.max() < 4
    observed = x[np.arange(12), selected]
    assert np.isfinite(score(observed, g, method))
    if method != "raw_energy":
        assert 0 <= analytic_pvalue(observed, g, method) <= 1
    else:
        with pytest.raises(ValueError):
            analytic_pvalue(observed, g, method)


def test_reject_invalid_inputs():
    with pytest.raises(ValueError):
        minimum_dispersion([[np.nan]])
    with pytest.raises(ValueError):
        select(np.ones((3, 2, 4)), np.ones(3))
    with pytest.raises(ValueError):
        select(np.ones((3, 2, 4)), np.ones(4), "bad")
    with pytest.raises(ValueError):
        span_energy([], [0])
    with pytest.raises(ValueError):
        analytic_pvalue(np.ones((5, 2)), np.ones((4, 2)), "trait_pos")


def test_replacement_energy_matches_direct_recomputation():
    from research.dispersion.refinement import replacement_pvalues

    rng = np.random.default_rng(7630)
    for n in (1, 4, 12):
        others = normalized(rng, (n, 64))
        candidates = np.vstack([normalized(rng, (5, 64)), others[0]])
        g = key_for(42, 64, n + 1, "dispersion")
        p = replacement_pvalues(others, candidates, g)
        ref = [analytic_pvalue(np.vstack([others, x]), g) for x in candidates]
        np.testing.assert_allclose(p, ref, rtol=1e-10, atol=1e-13)
