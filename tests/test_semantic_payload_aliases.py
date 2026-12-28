import numpy as np
import pytest

from research.semantic_payload import aliases as a
from research.semantic_payload.books import board
from research.semantic_payload.channel import averaged_rank


def test_single_compatibility():
    for m in (1, 256, 65536):
        for alpha in (.001, .01, 1.):
            for lo, width in ((0., 1.), (0., 1e-10), (.2, .4), (1e-6, 1e-6)):
                old = averaged_rank(m, alpha, lo, width)
                new = a.conditional_outcome(m, 1, alpha, lo, width, 1)
                np.testing.assert_allclose(list(vars(new).values()), list(vars(old).values()),
                                           atol=1e-13)


def test_ties_null():
    for m in (1, 256, 65536):
        for level in (.001, .01, 1.):
            ans = a.conditional_outcome(m, 8, level, 0., 1., 8)
            assert ans.correct == pytest.approx(level/m, abs=1.e-12)
            assert ans.refuse == pytest.approx(1.-level)
            assert ans.wrong == pytest.approx(level*(1.-1./m), abs=1e-12)


def test_inclusion_and_control():
    small = a.book(9028, 8)
    big = a.book(9028, 16)
    assert (small.symbols == big.symbols[::257]).all()
    assert (small.uniforms == big.uniforms[::257]).all()
    for msg in (1, 11, 253):
        x = small.own(msg)
        rs = a.conditional_rs(8, msg, x, np.random.default_rng(42))
        assert not rs.independent
        assert np.array_equal(x, rs.own(msg))
        with pytest.raises(ValueError):
            small.own(msg)[0, 0] = 3


def test_sparse_and_broad_boundary():
    rng = np.random.default_rng(77)
    x = rng.integers(11, size=(256, 8, 10), dtype=np.uint8)
    x[37, 5] = x[2, 0]
    priority = rng.random(x.shape[:2])
    priority[37, 5] = 1e-9
    table = a.GroupBook(x, priority)
    idx = a.Index(table)
    for k in (1, 2, 9):
        cost = rng.integers(10, 99, size=(10, 11))
        cost[np.arange(10), x[2, 0]] = 0
        cost[:k] = 0
        grid = a.fast_board(cost)
        assert np.array_equal(grid.counts, board(cost).counts)
        answer = a.scan(grid, table)
        for level in (1.e-8, .001, .01, 1.):
            assert idx.read(grid, level) == (answer if answer.pvalue <= level else None)
    all_equal = a.fast_board(np.zeros((10, 11), int))
    assert idx.read(all_equal, .01) == a.scan(all_equal, table)


def test_exact_sparse_enumeration():
    x = np.tile(np.arange(11), (10, 1))+3
    grid = a.fast_board(x)
    for d in (30, 31, 32, 33):
        codes, cost = a._low_cost(grid, d)
        assert len(np.unique(codes)) == grid.counts[:d+1].sum()
        assert np.array_equal(np.bincount(cost), grid.counts[:d+1])


def test_selector_preserves_tie_order():
    plans = np.zeros((8, 10), int)
    costs = np.tile(np.arange(11), (10, 1))
    grids = [a.fast_board(costs)]*8
    assert a.choices(plans, [grids, grids]) == dict(One=0, Eight=0, A8=0, Pair8=0)


def test_word_change_cap_and_terms():
    from research.semantic_payload.alias_edit import light, words, distance
    from research.semantic_payload.alias_extract import compare

    source = ['One red balloon.', 'A very small blue ball flew out of sight.']
    edits = ['One blue balloon.', 'Two large green balls dropped.']
    v = light(source, edits)
    assert v == edits[0]+' '+source[1]
    assert distance(words(v), words(' '.join(source))) == 1
    stats = compare("One pupil won't try the test.", 'One child will try once.')
    assert stats['neg_change']
    assert stats['removed'] == ['test']


def test_held_out_laboratory_ids():
    from research.semantic_payload.alias_prepare import tasks
    from research.semantic_payload.alias_report import aggregate_fixed

    assert len(set(m for _, m in tasks())) == 24
    sample = [dict(valid=True, p=.004, right=True, ber=0.),
              dict(valid=True, p=.0011, right=False, ber=.5),
              dict(valid=False, p=.00001, right=False, ber=.5)]
    assert aggregate_fixed(sample, .01) == dict(n=3, correct=1, wrong=1, refuse=1,
                                               accepted_ber=.25)
    assert aggregate_fixed(sample, .001)['accepted_ber'] is None


def test_cli_refusal_and_options():
    from research.semantic_payload.cli import TeachingExample

    with pytest.raises(ValueError):
        TeachingExample(None, bits=12, seed=2027, alpha=.01)
    with pytest.raises(ValueError):
        TeachingExample(None, bits=8, seed=2027, alpha=.03)
    class SyntheticEncoder:
        def encode(self, text):
            return np.ones(3)/np.sqrt(3)
    channel = TeachingExample(SyntheticEncoder(), bits=8, seed=2027, alpha=.01)
    assert not channel.read(' ... ').accepted
    with pytest.raises(ValueError):
        channel.write(256)
    with pytest.raises(ValueError):
        channel.write(-1)
    wide = TeachingExample(SyntheticEncoder(), bits=16, seed=2027, alpha=.01)
    assert not wide.read(' ... ').accepted
    with pytest.raises(ValueError):
        wide.write(65536)


def test_confirm_distinct_uniform_labels():
    from research.semantic_payload.confirm_prepare import labels, external_ids, PER_KEY

    m = labels()
    assert len(set(m)) == 96
    assert min(m) >= 0 and max(m) < 65536
    groups = external_ids()
    assert len(set(groups)) == 12
    assert np.bincount(np.array(groups)//PER_KEY).tolist() == [4,4,4]
