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


def test_trend_initializer_is_exact_for_the_raw_numerator():
    from itertools import permutations
    from research.dispersion.trend import direction, initialize, weights

    rng = np.random.default_rng(7630)
    x = normalized(rng, (4, 2, 14))
    for positional in (False, True):
        key = direction(42, 4, 14, "position" if positional else "trend")

        def objective(a):
            if positional:
                return np.sum((a - a.mean(axis=0)) * key)
            return weights(4) @ a @ key

        best = max(
            objective(x[np.arange(4), variants][list(order)])
            for order in permutations(range(4)) for variants in product(range(2), repeat=4)
        )
        result = initialize(x, key, position=positional)
        assert objective(result.apply(x)) == pytest.approx(best)


def test_trend_null_and_updated_selector():
    from research.dispersion.trend import detect, direction, encode, weights

    rng = np.random.default_rng(2026)
    x = normalized(rng, (12, 4, 42))
    g = direction(42, 12, 42, "trend")
    mark = encode(x, g)
    z = mark.apply(x)
    u, _, vt = np.linalg.svd(z - z.mean(axis=0), full_matrices=False)
    normal_direction = weights(12) @ u[:, :-1] @ vt[:-1]
    assert np.linalg.norm(normal_direction) == pytest.approx(1.0)
    p, valid = detect(z, g)
    assert valid and p == pytest.approx(norm.sf(normal_direction @ g))
    assert p <= detect(encode(x, g, "initial").apply(x), g)[0] + 1e-12
    assert detect(np.repeat(z[:1], 12, axis=0), g) == (1, False)


def test_combined_product_cdf():
    from research.dispersion.trend import combined_pvalue

    # n=2 gives F_D masses 1/2 at 1/2 and 1/2 at 1.
    assert combined_pvalue(2, 0.5, 0.5) == pytest.approx(0.375)
    assert combined_pvalue(2, 1, 0.75) == pytest.approx(0.875)
    assert combined_pvalue(7, 1, 1) == pytest.approx(1.0)


def test_trend_controls_preserve_every_source_once():
    from research.dispersion.trend import METHODS as TREND_METHODS
    from research.dispersion.trend import detect, direction, encode

    x = normalized(np.random.default_rng(50), (12, 4, 96))
    for method in TREND_METHODS:
        key = direction(55, 12, 96, method)
        mark = encode(x, key, method)
        np.testing.assert_array_equal(np.sort(mark.order), np.arange(len(x)))
        assert np.all((0 <= mark.variants) & (mark.variants < x.shape[1]))
        left = mark.order % 4 != 0
        y = mark.apply(x)[left]
        assert len(y) == 9
        p, valid = detect(y, key, method)
        assert valid and 0 <= p <= 1


def test_gap_score_equals_known_two_item_probability():
    from research.dispersion.trend import expected_inversions

    assert expected_inversions([0, 0]) == pytest.approx(0.5)
    assert expected_inversions([2.0, 1.0]) == pytest.approx(norm.sf(np.sqrt(2.0)))
    z = np.array([3, 5, 4, -3, 3])
    assert expected_inversions(z) == pytest.approx(expected_inversions(z[::-1]))


def test_gap_selector_and_shared_inverse_null():
    from research.dispersion.trend import detect, direction, encode, expected_inversions
    from wassermark.semantic import order_projection

    x = normalized(np.random.default_rng(945), (12, 4, 96))
    g = direction(55, 12, 96, "gaps")
    scores = []
    for method in ("initial_inversions", "gaps"):
        chosen = encode(x, g, method)
        projection, _ = order_projection(chosen.apply(x), g)
        assert np.all(np.diff(projection) > 0)
        scores.append(expected_inversions(projection))
    assert scores[1] <= scores[0]
    assert len({
        detect(x[:, 0], g, method) for method in
        ("initial_inversions", "inversions", "raw_inversions", "gaps", "h1")
    }) == 1
