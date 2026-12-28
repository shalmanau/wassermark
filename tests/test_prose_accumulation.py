import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import norm

from research.prose_accumulation.corpus import allocate, blend, diagnostic
from research.prose_accumulation.fields import (
    C, CORE, bound, conditional, cosine, directions, feature, fold, moments,
    overlaps, paired_mean, projection_norms, projections, scalar_reader,
    second_moment, select, sender_rows, signal,
)


def test_dct_orthogonality_and_same_length():
    rng = np.random.default_rng(5760)
    for m in (1, 2, 8, 11, 12, 17, 47):
        np.testing.assert_allclose(cosine(m).T@cosine(m), np.eye(m), atol=2.e-14)
        y, k = rng.normal(size=(2, m, 30))
        np.testing.assert_allclose(signal(k, feature(y, 'C3U')),
                                   signal(cosine(m)@k, feature(y, 'Raw')), atol=2.e-14)
        np.testing.assert_allclose(signal(k, feature(y, 'C3F')),
                                   signal(cosine(m)@k, feature(y, 'Center')), atol=2.e-14)


@pytest.mark.parametrize('name', CORE)
def test_fold_and_posterior_law(name):
    rng = np.random.default_rng(5761)
    m, dim, nkeys = 5, 6, 30000
    x = rng.normal(size=(m, 2, dim))
    x[2, 1] = x[2, 0]
    d = directions(x)
    keys = rng.normal(size=(nkeys, m+1, dim))
    signs = np.array([1, 1, -1, 1, -1])
    spectral = name.startswith('C3')
    z = projections(keys, d, spectral)
    shifted = fold(keys, d, signs, spectral)
    choices = select(d, shifted, signs < 0, spectral)
    np.testing.assert_array_equal(choices, np.broadcast_to(signs < 0, choices.shape))
    np.testing.assert_allclose(np.linalg.norm(shifted, axis=(1, 2)), np.linalg.norm(keys, axis=(1, 2)))
    for n in (m-1, m, m+1):
        y = rng.normal(size=(n, dim))
        v = feature(y, name)
        b = overlaps(v, d, spectral)
        values, null = conditional(keys, z, v, b, signs)
        np.testing.assert_allclose(values, signal(shifted, v), atol=2.e-14)
        mean, var = moments(signs*b)
        assert np.mean(values) == pytest.approx(mean, abs=.025)
        assert np.var(values) == pytest.approx(var, abs=.03)
        assert np.var(null) == pytest.approx(1., abs=.03)
        assert np.mean(null >= norm.isf(.01)) == pytest.approx(.01, abs=.003)
        assert abs(b[2]) < 1.e-14


def test_span_and_likelihood_ratio():
    # Projecting all contrast directions gives sign indicators, none gives the null.
    d = np.eye(4)
    np.testing.assert_array_equal(projection_norms(d, np.eye(4)), np.ones(4))
    np.testing.assert_array_equal(projection_norms(d, np.eye(4)[1:]), [0., 1., 1., 1.])
    assert second_moment(np.zeros(4)) == 1.
    assert second_moment(np.ones(4)) == 16.
    assert bound(np.zeros(4), .01) == .01
    assert bound(np.ones(4), .001) == .016
    r = np.array([.25, .6, .75])
    z = np.random.default_rng(5762).normal(size=(100000, len(r)))
    lr = (2*ndtr(r*z/np.sqrt(1.-r*r))).prod(axis=1)
    assert lr.mean() == pytest.approx(1., abs=.015)
    assert np.mean(lr*lr) == pytest.approx(second_moment(r), abs=.035)
    assert bound(r, .01) >= .01


def test_paired_mean_oracle_for_arbitrary_output_counts():
    rng = np.random.default_rng(5763)
    v0 = feature(rng.normal(size=(3, 10)), 'C3S')
    v1 = feature(rng.normal(size=(8, 10)), 'C3S')
    delta = v0.copy()
    delta = np.vstack((delta, np.zeros((2, 10))))-v1[:5]
    for spectral in (False, True):
        raw = sender_rows(delta, 5, spectral).copy()
        # A dropped DC mode leaves a zero row. Any unit direction is optimal there.
        raw[np.linalg.norm(raw, axis=1) < 1.e-14, 0] = 1.
        optimum = raw/np.linalg.norm(raw, axis=1, keepdims=True)
        achieved = C*.5*(overlaps(v0, optimum, spectral).sum()-overlaps(v1, optimum, spectral).sum())
        assert achieved == pytest.approx(paired_mean(v0, v1, optimum, spectral))
        assert achieved <= C*np.sqrt(5)+1.e-12


def test_resegmentation_and_blind_refusal():
    text = ('This is one.', 'Now two more.', 'We have three.', 'One final sentence.')
    pairs = tuple(zip(allocate(text, 3), allocate(text[:2], 3), strict=True))
    assert blend(pairs, (0, 0, 0)) == text
    assert blend(pairs, (1, 1, 1)) == text[:2]
    for mode, change in [('merge', -1), ('split', 1)]:
        out = diagnostic(text, mode)
        assert len(out) == len(text)+change
        assert ' '.join(text) == ' '.join(out)
    assert scalar_reader(np.ones((3, 6)), np.ones((3, 6)), 'C3S') == 1.
    for name in CORE:
        assert scalar_reader(np.empty((0, 7)), np.ones((3, 7)), name) == 1.


def test_mixed_choices_and_projection_tables():
    from research.prose_accumulation.mixed import gather, plans
    from research.prose_accumulation.fields import COUNTER
    rng = np.random.default_rng(5764)
    d, m, n = 30, 7, 48
    y = rng.normal(size=(6, d))
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    x = rng.normal(size=(m, 2, d))
    x /= np.linalg.norm(x, axis=2, keepdims=True)
    g = rng.normal(size=(n, m+3, d))
    lengths = rng.integers(0, m+4, size=n)
    rows = rng.integers(len(y), size=(n, m+3))
    rows[0] = 2
    selected = plans(x, directions(x), g, rng.integers(2, size=(n, m)))
    for name in (*CORE, *COUNTER):
        p = gather(y, g, lengths, rows, name)
        expected = [scalar_reader(y[row[:k]], key, name)
                    for key, row, k in zip(g, rows, lengths, strict=True)]
        np.testing.assert_allclose(p, expected, atol=1.e-11)
        if name.startswith('SemField'):
            for t, key in enumerate(g):
                polarity = 1.
                total = np.zeros(d)
                for i, options in enumerate(x):
                    candidate = options+total
                    values = (candidate@key[0])/np.linalg.norm(candidate, axis=1)
                    if i == 0 and name == 'SemField-PL':
                        polarity = np.sign(values[np.abs(values).argmax()])
                    pick = int(np.argmax(polarity*values))
                    assert selected[name][t, i] == pick
                    total += options[pick]


def test_public_summary_and_finite_upper_bounds():
    import json
    from pathlib import Path
    from research.prose_accumulation.report import collect
    folder = Path(__file__).resolve().parents[1]/'research'/'prose_accumulation'
    pilot, marks, summary = [json.loads((folder/(s+'.json')).read_text()) for s in
                             ('pilot', 'grades', 'summary')]
    assert collect(pilot, marks) == summary
    assert summary['checks']['max_error'] < 1.e-9
    for row in pilot['rows']:
        assert row['length'] == row['active']
        actual = np.asarray(row['moments']['expected']).mean(axis=1)
        assert np.all(actual <= np.asarray(row['moments']['upper_mean'])+1.e-12)
        for group in row['moments']['span']:
            for cell in group:
                assert 1. <= cell['m2'] <= 2.**row['active']
    assert all(0 <= count <= block['n_fresh']
               for block in summary['outputs'].values() for level in block['counts'].values()
               for data in level.values() for method in data['total'] for count in method)
