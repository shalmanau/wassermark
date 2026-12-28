"""Small exact examples and failure cases for the detection protocol."""

from itertools import product

import numpy as np
import pytest

from wassermark.evaluation import (
    assert_disjoint_sources,
    empirical_pvalues,
    empirical_threshold,
    fixed_key_report,
    holm_adjust,
    key_pvalues,
    mcnemar_exact,
    np_threshold,
    paired_delta,
    rank_auc,
    rate,
)


def test_ties_and_smallest_possible_p():
    p = empirical_pvalues([2, 1, 2, 0], [-1, 0, 1, 1.5, 2, 3])
    np.testing.assert_allclose(p, [1, 1, 0.8, 0.6, 0.6, 0.2])
    with pytest.raises(ValueError, match="insufficient"):
        empirical_threshold(np.arange(998), 0.001)
    assert empirical_threshold(np.arange(999), 0.001) == 998
    assert empirical_threshold(np.arange(99), 0.29) == 70


def test_threshold_at_floating_point_rank_boundaries():
    for m in (3, 7, 100, 1001):
        x = np.arange(m - 1)
        p = empirical_pvalues(x, np.arange(m))
        for i in (1, 2, m - 1):
            alpha = i / m
            assert empirical_threshold(x, alpha) == m - 1 - i
            if i > 1:
                below = np.nextafter(alpha, 0)
                assert np.array_equal(np.arange(m) > empirical_threshold(x, below), p <= below)


def test_threshold_matches_rank_exhaustively():
    scores = np.arange(-1, 3.5, 0.5)
    for null in product((0, 1, 2), repeat=4):
        p = empirical_pvalues(null, scores)
        for alpha in (0.2, 0.3999, 0.4, 0.6, 0.8, 0.99):
            assert np.array_equal(p <= alpha, scores > empirical_threshold(null, alpha))


def test_np_threshold_high_confidence_is_a_different_target():
    # A maximum order statistic can first certify 0.1% with 95% confidence
    # at n=2995 under an iid continuous null.
    with pytest.raises(ValueError, match="insufficient"):
        np_threshold(np.arange(2994), 0.001)
    assert np_threshold(np.arange(2995), 0.001) == 2994
    assert np_threshold(np.arange(10000), 0.001) == 9995
    assert empirical_threshold(np.arange(10000), 0.001) == 9990
    # P(Bin(3, 0.5) < 2) = 0.5. Equality at the limit is admissible.
    assert np_threshold([1, 2, 3], 0.5, 0.5) == 2


def test_exact_exchangeable_ranks_and_ties():
    for population in (np.arange(100), np.repeat(np.arange(5), 20)):
        # Conditional on an unordered null sample, each index is equally likely.
        p = np.array([
            empirical_pvalues(np.delete(population, i), [x])[0]
            for i, x in enumerate(population)
        ])
        for alpha in (0.01, 0.1, 0.5):
            assert np.mean(p <= alpha) <= alpha
    matrix = [[0, -1, 0], [1, 0, 3], [3, 3, 4]]
    np.testing.assert_allclose(key_pvalues([1, 2, 3], matrix), [0.25, 0.5, 1.0])


def test_rate_counts_and_two_different_intervals():
    r = rate(0, 2995)
    assert r["lo"] == 0
    assert r["upper_one_sided"] == pytest.approx(1 - 0.05 ** (1 / 2995))
    assert r["upper_one_sided"] < 0.001 < r["hi"]
    assert rate(0, 2994)["upper_one_sided"] > 0.001
    assert rate(1, 1)["hi"] == rate(1, 1)["upper_one_sided"] == 1
    assert rate(1, 1)["lo"] == pytest.approx(0.025)
    assert rate(2, 4)["estimate"] == 0.5


@pytest.mark.parametrize("k,n", [(-1, 2), (0, 0), (3, 2), (0.5, 1), (False, 1)])
def test_bad_rate(k, n):
    with pytest.raises(ValueError):
        rate(k, n)


def test_rank_auc_half_ties():
    assert rank_auc([0, 2], [0, 1]) == 0.625
    assert rank_auc([3], [3, 3]) == 0.5


def test_fixed_key_report_disjoint_by_source():
    args = dict(
        calibration=[1, 0, 2, 2],
        negative=[2, 4],
        positive=[3, 9],
        calibration_ids=["a", "b", "c", "d"],
        negative_ids=["e", "f"],
        positive_ids=["e", "f"],
        alpha=0.2,
    )
    report = fixed_key_report(**args)
    assert report["threshold_strict_gt"] == 2
    assert report["fpr"]["k"] == 1
    assert report["tpr"]["k"] == 2
    for bad in (["e", "e"], ["a", "e"], ["e"], ["e", np.nan]):
        with pytest.raises(ValueError):
            fixed_key_report(**dict(args, positive_ids=bad))
    assert_disjoint_sources(dev=[1, 1], test=[2, 2])
    with pytest.raises(ValueError, match="shares"):
        assert_disjoint_sources(dev=["X"], calib=["Y"], test=["Z", "X"])


def test_paired_delta_groups_sources_and_is_reproducible():
    # A row-weighted answer would be 0.5. Source-weighting gives zero.
    a = [1, 1, 1, 0]
    b = [0, 0, 0, 1]
    ids = ["X", "X", "X", "Y"]
    result = paired_delta(a, b, ids, draws=500)
    assert result["delta"] == 0
    assert result["n_sources"] == 2 and result["n_pairs"] == 4
    assert (result["lo"], result["hi"]) == (-1, 1)
    assert result == paired_delta(a[::-1], b[::-1], ids[::-1], draws=500)
    with pytest.raises(ValueError):
        paired_delta(a, b, ["X"] * 4)


def test_paired_exact_and_multiple_testing():
    assert mcnemar_exact([1, 1], [1, 1], [1, 2])["p"] == 1
    result = mcnemar_exact([1] * 6, [0] * 6, range(6))
    assert result["p"] == pytest.approx(2 / 64)
    assert result["a_only"] == 6 and result["b_only"] == 0
    with pytest.raises(ValueError):
        mcnemar_exact([1, 0], [0, 0], [1, 1])
    with pytest.raises(ValueError):
        mcnemar_exact([1, 0.5], [0, 0], [1, 2])
    np.testing.assert_allclose(holm_adjust([0.03, 0.04, 0.01]), [0.06, 0.06, 0.03])


@pytest.mark.parametrize("values", [[], np.array([np.nan]), [np.inf], [[1]]])
def test_bad_scores(values):
    with pytest.raises(ValueError):
        empirical_pvalues(values, [1])
    with pytest.raises(ValueError):
        rank_auc([1], values)


def test_shape_and_probability_guards():
    with pytest.raises(ValueError):
        key_pvalues([0], [[0], [0]])
    with pytest.raises(ValueError):
        paired_delta([0, 1], [0], [1, 2])
    with pytest.raises(ValueError):
        holm_adjust([1.1])
    for alpha in (0, -0.5, 1, 1.5, np.nan):
        with pytest.raises(ValueError):
            empirical_threshold([1, 2], alpha)
