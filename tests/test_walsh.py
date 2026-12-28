from itertools import product

import numpy as np
import pytest

from research.prose_accumulation.fields import C
from research.prose_accumulation.walsh import (
    MATRIX, NAMES, Corpus, alignment, components, convert, cube, design,
    feature_batch, first, frame, pack, polar,
)


def test_polar_orthogonality_low_rank_xor_and_gain():
    signs = cube(5)
    np.testing.assert_array_equal(pack(signs), np.arange(len(signs)))
    u = signs/np.sqrt(5.)
    l = first(signs, u)
    code = polar(l)
    assert code.rank == 5
    info = components(signs, u, l, code)
    assert info['realized'] == pytest.approx(C*np.sqrt(5))
    assert info['first'] == pytest.approx(1.)
    assert info['effective_rank'] == pytest.approx(5.)
    xor = (signs[:, 0]*signs[:, 1])[:, None]
    l = first(signs, xor)
    code = polar(l)
    assert code.rank == 0
    np.testing.assert_allclose(code.extra, np.eye(5))
    assert components(signs, xor, l, code)['higher'] == pytest.approx(1.)
    reduced = ((signs[:, 0]+signs[:, 1])*.5)[:, None]
    l = first(signs, reduced)
    code = polar(l)
    assert code.rank == 1
    np.testing.assert_allclose(code.reader@code.reader.T+code.extra@code.extra.T,
                               np.eye(5), atol=1e-14)
    assert code.nuclear == pytest.approx(1/np.sqrt(2))


def test_low_degree_exact_and_odd_alias_bound():
    rng = np.random.default_rng(5765)
    for m in (1, 2, 5, 9):
        x = cube(m)
        samples = design(m, rng, 1)
        np.testing.assert_array_equal(samples.T@samples, len(samples)*np.eye(m))
        a = rng.normal(size=(m, m))
        f = x@a+x*(x@a)+1.
        np.testing.assert_allclose(first(x, f), first(samples, f[pack(samples)]), atol=1.e-13)
    # Exhaust all random shifts, including aliasing at odd order.
    x = cube(6)
    y = rng.normal(size=(len(x), 6))
    b = design(6, rng, 1)
    l = first(x, y)
    high = components(x, y, l, polar(l))['higher_odd']
    offsets = np.stack([first(b*s, y[pack(b*s)])-l for s in x])
    np.testing.assert_allclose(offsets.mean(0), 0., atol=1.e-13)
    assert np.mean(np.sum(offsets**2, axis=(1, 2))) <= high+1.e-12


def test_conditional_and_unconditional_signal():
    rng = np.random.default_rng(5766)
    m = 5
    x = cube(m)
    y = rng.normal(size=(len(x), 6))
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    l = first(x, y)
    code = polar(l)
    g = rng.normal(size=(40000, 6))
    h = rng.normal(size=(40000, 5))
    z = code.scores(g, h)
    marked = np.einsum('ij,ij->i', g, y[pack(z)])
    expected = C*np.sum(l*code.reader)
    assert np.mean(marked) == pytest.approx(expected, abs=.022)
    y0 = y[0]
    target = np.sum(g*y0, axis=1)+(np.abs(z)-z)@(code.reader@y0)
    assert target.mean() == pytest.approx(C*np.sum(code.reader@y0), abs=.02)
    assert np.max(np.abs(np.cov(z.T)-np.eye(m))) < .025


@pytest.mark.parametrize('name', NAMES)
def test_feature_coordinates_and_order(name):
    rng = np.random.default_rng(5767)
    a = rng.normal(size=(10, 23))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    slots = np.arange(10).reshape(5, 2)
    slots[-1, 1] = -1
    table = Corpus.from_rows(a, slots)
    selected = cube(5)
    short = table.features(selected, name)
    direct = np.stack([feature_batch(table.original(s)[None], name)[0] for s in selected])
    full = convert(short, table.basis.T, name in MATRIX)
    np.testing.assert_allclose(full, direct, atol=1.e-12)
    q = frame(a[:5])
    np.testing.assert_allclose(convert(full, q, name in MATRIX),
                               convert(short, table.basis.T@q, name in MATRIX), atol=1.e-12)
    permuted = a[[0, 3, 5, 1, 6, 8, 2, 7, 4, 9]]
    before = feature_batch(a[None], name)
    after = feature_batch(permuted[None], name)
    if name == 'Slope':
        assert np.linalg.norm(before-after) > 1.e-3
    else:
        np.testing.assert_allclose(before, after, atol=1.e-12)
    if name not in ('Sum', 'Quad'):
        np.testing.assert_allclose(feature_batch(np.ones((3, 7, 6)), name), 0., atol=1.e-12)


def test_order_oracle_identifies_displaced_matches():
    d = np.eye(5)
    y = d[[4, 3, 2, 1]]
    diagonal, monotone, free = alignment(d, y, 1.)
    assert diagonal == pytest.approx(C/2.)
    assert monotone == pytest.approx(C/2.)
    assert free == pytest.approx(2.*C)
    rng = np.random.default_rng(5768)
    d, y = rng.normal(size=(5, 4)), rng.normal(size=(3, 4))
    cost = -C*(d@y.T)/np.sqrt(3.)
    paths = [t for t in product(range(5), repeat=3) if len(set(t)) == 3]
    monotone = [t for t in paths if tuple(sorted(t)) == t]
    value = lambda t: sum(cost[i, j] for j, i in enumerate(t))
    np.testing.assert_allclose(alignment(d, y, -1.),
                               [cost.trace(), max(map(value, monotone)), max(map(value, paths))])


def test_unequal_pools_simplices_attain_bound():
    # m2 = 1/sqrt(pi), m3 = 3/(2*sqrt(pi)).
    sizes = [2, 3, 3]
    b = np.array([1./np.sqrt(np.pi), 1.5/np.sqrt(np.pi), 1.5/np.sqrt(np.pi)])
    b *= np.sqrt(np.array(sizes)/(np.array(sizes)-1))
    v = b*b/np.sum(b*b)
    blocks = []
    for n, weight in zip(sizes, v, strict=True):
        h = np.eye(n)-1./n
        blocks.append(h*np.sqrt(weight*n/(n-1)))
    indices = np.array(list(product(*(range(n) for n in sizes))))
    f = np.concatenate([block[indices[:, i]] for i, block in enumerate(blocks)], axis=1)
    np.testing.assert_allclose(np.linalg.norm(f, axis=1), 1.)
    a = []
    for i, n in enumerate(sizes):
        mk = b[i]*np.sqrt((n-1.)/n)
        for j in range(n):
            a.append((f[indices[:, i] == j].mean(0)-f.mean(0))*mk/(n-1.))
    assert np.linalg.svd(a, compute_uv=False).sum() == pytest.approx(np.linalg.norm(b))


def test_walsh_report_reproduces_without_text():
    import json
    from pathlib import Path
    from research.prose_accumulation.walsh_report import collect
    folder = Path(__file__).resolve().parents[1]/'research'/'prose_accumulation'
    pilot, reference, summary = [json.loads((folder/(s+'.json')).read_text()) for s in
                                 ('walsh_pilot', 'pilot', 'walsh_summary')]
    assert collect(pilot, reference) == summary
    assert summary['max_error'] < 1.e-8
    for row in pilot['rows']:
        assert row['fast_calls'] <= row['full_calls']
        for info in row['stats'].values():
            for channel in info['channel']:
                assert channel['transfer'] <= channel['maximum']+1.e-10
                assert channel['conditional'] <= channel['conditional_max']+1.e-10
