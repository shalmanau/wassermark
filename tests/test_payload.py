"""Small independent checks for S1. See research/payload/verify.py for MC."""
from itertools import permutations

import numpy as np
import pytest
from scipy.special import ndtr

from wassermark import fractional as h8
from wassermark import payload as p
from wassermark import semantic as h1


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
@pytest.mark.parametrize("code", p.CODES)
def test_all_words_and_global_cutoffs(bits, code):
    rng = np.random.default_rng(443)
    g = p.draw_templates(rng, bits, 11, code=code)
    w = rng.normal(size=(6, 11))
    scores = (g * w).sum(axis=(1, 2))
    decoded = p.from_scores(scores, bits, code)
    scores_by_word = []
    for a in range(2**bits):
        field = p._word_field(g, a, bits, code)
        scores_by_word.append(np.sum(w * field))
    assert np.argmax(scores_by_word) == decoded.word
    assert np.isclose(np.max(scores_by_word), decoded.score)
    for alpha in (.001, .01, .5, .99):
        c = p.cutoff(alpha, bits, code)
        assert abs(float(p.overall_pvalue(c, bits, code)) - alpha) < 1e-12


@pytest.mark.parametrize("carrier", p.CARRIERS)
def test_all_orders_are_checked(carrier):
    rng = np.random.default_rng(12471)
    x = rng.normal(size=(6, 16))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    g = p.draw_templates(rng, 4, 16, carrier=carrier)
    rows = p.vectors(x, carrier)
    for a in (1, 12):
        field = p._word_field(g, a, 4, "paired")
        perm = p.encode(x, g, a, 4, carrier=carrier)
        assert np.array_equal(np.sort(perm), np.arange(len(x)))
        y = x[perm]
        np.testing.assert_allclose(p.vectors(y, carrier), rows[perm], atol=1e-10)
        values = rows @ field.T
        c = p.basis(len(x), carrier)
        score = (values[perm] * c).sum()
        assert all((values[list(idx)] * c).sum() <= score + 1e-10
                   for idx in permutations(range(len(x))))
        z = p.probes(rows[perm], g, carrier)
        assert abs(abs(z[min(a, 15-a)]) - abs(score / np.linalg.norm(c.T @ rows[perm]))) < 1e-12
        if carrier == "trend":
            assert np.array_equal(perm, h1.watermark_order(x, field[0]))
        else:
            shape = "linear" if carrier == "smooth" else carrier
            geom = "R" if carrier == "left" else "U"
            truth = h8.mark(x, field, geometry=geom, shape=shape)
            assert np.array_equal(perm, truth)
            if carrier != "left":
                expected = h8.detect(y, field, geometry=geom, shape=shape)
                assert abs(expected.z - z[min(a, 15-a)] * (1 if a < 8 else -1)) < 1e-10
        result = p.decode(y, g, 4, carrier=carrier)
        assert result.word == p.from_scores(z, 4).word
        assert abs(result.pvalue - p.from_scores(z, 4).pvalue) < 1e-10


def test_repeated_key_and_fresh_width():
    rng = np.random.default_rng(1247)
    x = rng.normal(size=(12, 24))
    g = p.draw_templates(rng, 1, 24)
    for a in (0, 1):
        order = p.encode(x, g, a, 1)
        assert np.array_equal(order, p.encode(x, g, a, 1))
        assert p.decode(x[order], g, 1).word == a
        perm = rng.permutation(len(x))
        np.testing.assert_array_equal(perm[p.encode(x[perm], g, a, 1)], order)
    assert p.from_scores([-8], 1).accepted() == 1
    assert p.from_scores([0], 1).accepted() is None
    assert p.from_scores([8], 1).accepted() == 0


def test_refusals_and_shape_errors():
    rng = np.random.default_rng(1168)
    x = rng.normal(size=(12, 24))
    g = p.draw_templates(rng, 3, 24)
    x[1] = x[0]
    assert p.encode(x, g, 5, 3) is None
    assert p.decode(x, g, 3) == p.Decoded(None, 1., None)
    for b in (0, 9):
        with pytest.raises(ValueError):
            p.draw_templates(rng, b, 12)
    for a in (8, -1):
        with pytest.raises(ValueError):
            p.encode(x, g, a, 3)
    with pytest.raises(ValueError):
        p.decode(x, g, 2)
    with pytest.raises(ValueError):
        p.conditional_rates(np.array([1., 2.]), 3, .01, "signs")
    with pytest.raises(ValueError):
        p.cutoff(1, 4)
    with pytest.raises(ValueError):
        p.decode(x, np.full_like(g, np.nan), 3)


def test_one_bit_and_antipodes():
    z = np.array([-3., -1., 1., 3.])
    pair = p.conditional_rates(z, 1, .01)
    independent = p.conditional_rates(z, 1, .01, "independent")
    assert np.array_equal(pair["fer"], (z < 0))
    assert np.array_equal(pair["ber"], pair["fer"])
    assert np.array_equal(pair["detect"], np.array([1., 0., 0., 1.]))
    assert np.array_equal(pair["joint"], np.array([0., 0., 0., 1.]))
    np.testing.assert_allclose(independent["fer"], ndtr(-z))
    np.testing.assert_allclose(independent["ber"], ndtr(-z))
    for b in (2, 4, 8):
        result = p.conditional_rates(z, b, .001)
        np.testing.assert_allclose(result["ber"] + result["ber"][::-1], 1.)
        assert np.all(result["joint"] <= result["detect"])
        assert np.all(result["joint"] <= 1 - result["fer"] + 1e-14)
