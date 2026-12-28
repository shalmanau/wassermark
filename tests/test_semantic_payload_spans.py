"""Independent small exhaustive check, down to whole-number rank success."""
from itertools import permutations, product

import numpy as np
import pytest
from scipy.special import rel_entr, softmax

from research.semantic_payload.channel import averaged_rank
from research.semantic_payload.span_model import DELTA, probabilities, posterior, quantize


def exhaustive(intervals, weights, response):
    t, n, q = response.shape
    pmf = np.zeros((q,)*n)
    mass = 0.
    assign = np.zeros_like(weights)
    for js in permutations(range(t), n):
        work = sorted(intervals[j] for j in js)
        if any(a[1] > b[0] for a, b in zip(work, work[1:])):
            continue
        p = float(np.prod(weights[list(js), np.arange(n)]))
        mass += p
        factors = []
        for i, j in enumerate(js):
            assign[j, i] += p
            factors.append(response[j, i])
        v = factors[0]
        for piece in factors[1:]:
            v = np.multiply.outer(v, piece)
        pmf += p*v
    return mass, assign/mass, pmf/mass


def rank(c):
    standard = c.ravel()
    result = np.empty_like(c, dtype=float)
    for i, cost in enumerate(standard):
        lo = float((standard < cost).mean())
        width = float((standard == cost).mean())
        result.flat[i] = averaged_rank(7, .15, lo, width).correct
    return result


@pytest.mark.parametrize('n', [2, 3, 4])
@pytest.mark.parametrize('seed', [221805, 221806, 221807])
def test_model(n, seed):
    rng = np.random.default_rng(seed)
    spans = [(2, 5), (1, 2), (0, 2), (4, 5), (1, 3), (0, 1), (2, 3), (3, 4)]
    sim = rng.normal(0., .3, size=(len(spans), n, 3))
    W, cond = probabilities(sim, rng.uniform(.25, 1.5, len(spans)), beta=6.)
    z, A, p = exhaustive(spans, W, cond)
    out = posterior(spans, W, cond)
    assert out.mass == pytest.approx(z, abs=1e-12)
    np.testing.assert_allclose(out.assignments, A, atol=1e-10)
    actual = np.stack([np.moveaxis(p, i, 0).reshape(3, -1).sum(axis=1) for i in range(n)])
    np.testing.assert_allclose(out.symbols, actual, atol=1e-10)
    rows = np.array(list(product(range(3), repeat=n)))
    costs = quantize(out.symbols)[np.arange(n), rows].sum(axis=1).reshape(p.shape)
    independent = actual[np.arange(n), rows].prod(axis=1).reshape(p.shape)
    tc = rel_entr(p, independent).sum()
    assert tc <= min(out.tc, out.entropy_cap)+1.e-9
    q = softmax(-DELTA*costs)
    assert rel_entr(p, q).sum() <= tc+n*DELTA**2/8.+1.e-9
    gap = float(((rank(-p)-rank(costs))*p).sum())
    assert -1.e-9 <= gap <= out.bound()+1.e-9


def test_impossible_and_zero_support():
    spans = [(1, 3), (1, 4)]
    W, cond = probabilities(np.ones((2, 2, 3)), np.ones(2))
    assert posterior(spans, W, cond) is None
    with pytest.raises(ValueError):
        quantize([[1., 0.]])
    out = posterior([(0, 1), (1, 2)], np.eye(2), cond)
    assert out.mass == 1.
    assert out.tc == 0.


def test_data_builder_without_source_rows():
    from research.semantic_payload.span_data import allowed, balanced, documents, section

    assert section('{"test":[1],"val": [2]}', 'val') == [2]
    assert allowed('Please play music')
    assert not allowed('a'*2+'@example.edu')
    assert not allowed('digit 1234567')
    d = balanced(True)
    assert d.shape == (22, 10)
    for row in d.T:
        assert np.array_equal(np.bincount(row), np.full(11,2))
    names = np.array([f'word {i}' for i in range(440)]).reshape(10,11,4)
    examples = documents(names, True)
    ids = {x for e in examples for key in ('query','sibling_query') for x in e[key]}
    assert len(ids) == 440


def test_repeated_matches_keep_positions():
    from research.semantic_payload.span_reader import make_windows

    spans, records, factors = make_windows('This is short. This is short.')
    assert records.count('this is short') == 2
    assert spans[0].tolist() == [0,3]
    assert spans[3].tolist() == [3,6]
    for size in (3,6,9,12,18):
        assert factors[factors[:,0]==size,1].sum() == pytest.approx(1.)


def test_same_costs_if_quotes_change():
    from research.semantic_payload.span_reader import SpanReader

    class Demo:
        def encode(self, text):
            rng = np.random.default_rng(sum(ord(c) for c in text))
            v = rng.normal(size=16)
            return v / np.linalg.norm(v)

    train = np.array([f'something {i}' for i in range(1760)]).reshape(10,11,16)
    reader = SpanReader(Demo(),train)
    a = ' '.join(f'“word the new {i}”' for i in range(10))
    b = a.replace('“','').replace('”','')
    before, _ = reader.read(a)
    after, _ = reader.read(b)
    for name in before:
        assert np.array_equal(before[name].costs, after[name].costs)
