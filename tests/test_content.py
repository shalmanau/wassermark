import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import chi2

from research.content.geometry import (
    blind, fields, geometry, incidence, keys, projected, split_text, unit,
)
from research.content.news import NEWS, inventory


def test_precommitted_choices():
    table = inventory()
    assert [r['variants'] for r in table.values()] == [155, 90, 66, 60, 35, 40, 11, 27]
    for plan in NEWS:
        for path in plan.summaries():
            assert set(plan.fixed) <= set(path)
            assert all(a < b for a, b in zip(path, path[1:]))
            assert plan.admits(path)


def test_sentences_are_blind_to_markup():
    text = 'В феврале 2023 г. Банк сообщил об этом.  Вчера было теплее!\nЛёд растаял.'
    assert split_text(text) == ('В феврале 2023 г. Банк сообщил об этом.',
                                'Вчера было теплее!', 'Лёд растаял.')
    assert split_text('Dr. Bob came. School No. 7 was there.') == (
        'Dr. Bob came.', 'School No. 7 was there.')
    assert all(v == 1. for v in blind('One unit.', None, 2027).values())


def test_invariance_in_vectors_and_deletion_correlation():
    rng = np.random.default_rng(133)
    x = rng.normal(size=(6, 12))
    h = x-x.mean(0)
    f = geometry(x)
    assert f.rank == 5
    np.testing.assert_allclose(f.p*np.sqrt(5), np.linalg.pinv(h)@h, atol=1e-12)
    z = np.vstack([x, x.mean(0), x[0]])[::-1]+rng.normal(size=12)
    np.testing.assert_allclose(f.p, geometry(z).p, atol=1e-12)
    for i in range(len(x)):
        y = geometry(np.delete(x, i, axis=0))
        assert np.sum(y.p*f.p) == pytest.approx(np.sqrt(4./5.))


@pytest.mark.parametrize('lead', [False, True])
def test_slepian_covariances(lead):
    rng = np.random.default_rng(135)
    x = rng.normal(size=(8, 12))
    paths = [(0, 1, 2), (0, 3, 5, 6), (0, 1, 2, 4), (0, 2)]
    if not lead:
        paths[-1] = (2, 3)
        with pytest.raises(ValueError):
            incidence(paths)
    comparison = incidence(paths, paired=not lead)
    p = np.stack([geometry(x[list(row)]).p.ravel() for row in paths])
    np.testing.assert_allclose(np.diag(p@p.T), 1., atol=1e-12)
    np.testing.assert_allclose(np.diag(comparison@comparison.T), 1., atol=1e-12)
    assert np.min(p@p.T-comparison@comparison.T) > -1.e-12
    if lead:
        orthogonal = np.vstack((np.zeros((1, 7)), np.eye(7)))
        p = np.stack([geometry(orthogonal[list(row)]).p.ravel() for row in paths])
        np.testing.assert_allclose(p@p.T, comparison@comparison.T, atol=1e-12)


def test_reduced_keys_and_direct_formulas():
    rng = np.random.default_rng(132)
    x = np.stack([unit(row) for row in rng.normal(size=(8, 32))])
    paths = [(0, 1, 2), (0, 3, 5, 6), (0, 1, 2, 4), (0, 2), (0, 0), (0,)]
    q = np.linalg.qr(x.T, mode='reduced')[0]
    g, v = keys(rng, 6, 32, 4)
    full = fields([geometry(x[list(a)]) for a in paths], g, v)
    small = fields([geometry(x[list(a)]@q) for a in paths], *projected(g, v, q))
    np.testing.assert_allclose(full, small, atol=1e-12)
    assert np.all(full[:, -1] == 1.)
    assert np.all(full[[0, 1, 5], -2] == 1.)
    a = x[:3]
    b = a-a.mean(0)
    proj = np.linalg.pinv(b)@b
    actual = [ndtr(-np.sum(g[0]*unit(agg))) for agg in (proj, b.T@b, a.T@a)]
    actual += [ndtr(-unit(a.sum(0))@v[0, 0]), ndtr(-np.sum(a*v[0, :3])/np.sqrt(3)),
               chi2.cdf(np.linalg.norm(proj@v[0, 0])**2, 2)]
    np.testing.assert_allclose(full[:, 0, 0], actual, atol=1e-12)
