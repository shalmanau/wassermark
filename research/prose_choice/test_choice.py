from itertools import permutations, product
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import combine_pvalues

from research.prose_choice.choice import (
    allocate, conditional, directions, feature, finite_test, gamma_pvalue, panel_hit,
    power_limits, quota_choice, rank_lr, read_text, unit,
)
from research.prose_choice.prepare import split, validate


def test_panel_integrity():
    source = Path(__file__).with_name("passages.json")
    data = validate(json.loads(source.read_text()))
    for article in data:
        for column in article[:, :5].T:
            assert split(" ".join(column)) == list(column)


def test_quota_symmetry_even_for_duplicates():
    # Exhaust all shuffles of four fixed rows, inspecting each as the primary.
    matrix = np.array([[1., 1], [1., 1], [2., 1], [-1., 1]])
    selected = []
    for order in permutations(range(4)):
        order = np.asarray(order)
        all_primary = [quota_choice(matrix[order][np.roll(np.arange(4), -i)],
                                    np.roll(np.arange(4), i)) for i in range(4)]
        assert sum(all_primary) == 2
        selected.append(quota_choice(matrix, order))
    # With all rows tied the shuffled arrival must stay uniform.
    counts = [quota_choice(np.ones((4, 2)), np.array(p)) for p in permutations(range(4))]
    assert sum(counts) == 12


def test_exact_tail_and_nearest():
    rng = np.random.default_rng(2027)
    by_label = np.round(rng.standard_normal((7, 4, 4)), 1)
    target = rng.integers(4, size=(7, 4))
    got = conditional(by_label, target)
    for i, row in enumerate(by_label):
        scores = [row[np.arange(4), p].sum() for p in product(range(4), repeat=4)]
        assert got[i] == np.mean(scores >= row[np.arange(4), target[i]].sum() - 1e-10)
    assert np.all(conditional(np.ones_like(by_label), target) == 1)
    assert np.allclose(panel_hit(target, target, 4), 1 / 4**4)


def test_sharp_bounds_and_finite_ranks():
    np.testing.assert_allclose(rank_lr(4, 4), np.array([1, 15, 65, 175]) / 64)
    for m in (1, 4, 5, 6):
        rank = np.array(list(product(range(4), repeat=m)))
        p = finite_test(rank)
        mass = np.prod(rank_lr(4, 4)[rank], axis=-1) / 4**m
        for a in (.01, .001, .5):
            limits = power_limits(m, 4, a)
            assert np.mean(p <= a) <= a
            assert np.isclose(limits["iid_finite_conservative"], mass[p <= a].sum())
            assert limits["iid_finite_randomized"] <= limits["iid_continuous"] + 1e-12
            if m == 1:
                assert np.isclose(limits["iid_continuous"], 1 - (1 - a)**4)
            assert np.isclose(power_limits(m, 1, a)["iid_continuous"], a)


def test_reader_knows_no_candidate_information():
    rng = np.random.default_rng(19)
    texts = np.array(["A.", "B.", "C.", "D.", "E.", "F."])
    x = unit(rng.normal(size=(6, 13)))
    q = unit(rng.normal(size=(6, 13)))
    source = [f"Source {i}!" for i in range(len(x))]
    lookup = dict(zip([*texts, *source], [*x, *q], strict=True))

    class Encoder:
        @staticmethod
        def encode(t):
            return np.stack([lookup[text] for text in t])

    for use_source in (True, False):
        obs = read_text(" ".join(texts), 2027, Encoder(), " ".join(source) if use_source else None)
        v = feature(x, q if use_source else None)
        p = ndtr((v * directions(2027, 6, 13)).sum(axis=-1))
        assert np.isclose(obs, 1 - combine_pvalues(p).pvalue)  # high values indicate selection
    assert read_text("A. B.", 2027, Encoder(), expected=6) == 1.0
    assert np.isfinite(gamma_pvalue([-150, 100, -128]))
    np.testing.assert_allclose(feature(x, x), x)
    identical = np.repeat(x[:, None], 4, axis=1)
    assert allocate(identical, q, rng).shape == (6,)

