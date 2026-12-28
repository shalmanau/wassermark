"""Invariants of P8d's conditional clock reconstruction and local indexing."""
from collections import Counter
import itertools

import numpy as np
import pytest
from scipy.special import gammaincc

from research.prose_race.context import AddressBook, BOS, METHODS
from research.prose_race.context_pilot import A, THRESHOLD, read, result, variations
from research.prose_race.lexical import normalize


def small_book():
    book = AddressBook.__new__(AddressBook)
    book.common = {2}
    book.nonrare = set()
    book.starts = set()
    return book


def test_address_is_prefix_only_and_unique_for_fresh_modes():
    book = small_book()
    ids = [2, 1, 2, 2, 1, 2, 1, 2]
    all_tags = book.tags(ids)
    assert all_tags[0][1] == (BOS, 0)
    assert all_tags[4][1] == (2, 2)
    assert all_tags[4][2] == ((2, 2), 0)
    for i, tags in enumerate(all_tags):
        assert tags == book.tags(ids[:i])[-1]
    fields = book.cells(ids)
    for method in METHODS[:4]:
        assert len(fields[method]) == len(ids)
    assert len(fields['first']) == 3


@pytest.mark.parametrize('which, radius', [(1, 1), (2, 2), (3, 2)])
def test_exact_condition_for_realigning_after_one_word(which, radius):
    book = small_book()
    segments = ([], [1], [2], [1, 2], [2, 1], [1, 2, 1])
    for prefix, before, after in itertools.product(segments, repeat=3):
        tail = [2, 1, 2, 2, 1, 2, 1, 2]
        tags, diff = [], Counter()
        for sign, block in ((1, before), (-1, after)):
            first = len(prefix)+len(block)+radius
            all_tags = [t[which] for t in book.tags(prefix+block+tail)]
            tags.append(all_tags[first:])
            for k, _ in all_tags[:first]:
                diff[k] += sign
        for a, b in zip(*tags, strict=True):
            assert a[0] == b[0]
            assert (a == b) == (diff[a[0]] == 0)


def test_one_frequent_insertion_can_destroy_whole_suffix():
    book = small_book()
    x = book.tags([2]*40)
    y = book.tags([2]*41)
    assert all(i[1] != j[1] for i, j in zip(x[1:], y[2:], strict=True))


def test_edit_is_real_and_location_shared():
    original = 'the word different occurs here and the insertion changes it'
    tokens = original.split()
    for seed in range(50):
        clean, deleted, inserted, added, replaced = variations(original, seed)
        assert clean == original
        index, = [i for i, pair in enumerate(zip(tokens, replaced.split(), strict=True))
                  if pair[0] != pair[1]]
        assert deleted.split() == tokens[:index]+tokens[index+1:]
        assert len(inserted.split()) == len(added.split()) == len(tokens)+1
    assert variations('', 1)[-1] == ''


def test_projection_and_direction():
    groups = normalize([None, 42, 42, 7], [.2, .3, .1, .4])
    assert groups == {42: .5, 7: .5}
    e = np.full(15, .001)
    for bit in (0, 1):
        chosen, p = read(e, bit, 8)
        assert chosen and p <= .001
        assert p == pytest.approx(2*gammaincc(15, -15*np.log(-np.expm1(-.001))))
        assert read(e, bit, 7) == (False, 1.)
        assert not read(-np.log(-np.expm1(-e)), bit, 8)[0]
        record = result(e, False, bit, 8, 15, False)
        assert record[8] == pytest.approx((1-A)*(1-p))
        assert record[10] == pytest.approx((1-A)*(1-p)**3)
    assert A + 2*THRESHOLD == .01


def test_conditional_exponential_clock_formula():
    rng = np.random.default_rng(42)
    p = np.asarray([.17, .53, .30])
    clocks = rng.exponential(size=(100_000, 3))
    time = clocks/p
    winner = np.argmin(time, axis=1)
    for i in range(len(p)):
        selected = clocks[winner == i]
        assert len(selected)/len(clocks) == pytest.approx(p[i], abs=.004)
        t = selected[:, i] / p[i]
        assert t.mean() == pytest.approx(1., abs=.03)
        for j in range(len(p)):
            if i != j:
                residual = selected[:, j] - p[j]*t
                assert (residual >= 0).all()
                assert residual.mean() == pytest.approx(1., abs=.03)
                assert abs(np.corrcoef(residual, t)[0, 1]) < .03


def test_accelerated_addresses_and_conditional_reuse():
    from research.prose_race.context_swap import ConditionalField, Swaps
    book = small_book()
    book.tok = None
    ids = [2, 1, 2, 3, 5, 2, 2, 9]
    points = Swaps(book).cells(ids, verify=True)['count1']
    tag, winner = points[0]
    choice = {tag: (0, winner, {winner: .3, 8: .7})}
    field = ConditionalField(choice, [.5], np.random.default_rng(42))
    observed = field.evidence(points, 8)
    assert observed == field.evidence(points, 8)
    assert observed[-1] == 1
    assert field.cache[tag, winner][1] == .15
    wrong = field.evidence([(tag, 8)]+points[1:], 8)
    assert wrong[-1] == 0
    assert field.cache[tag, 8][1] >= .35
    assert observed == field.evidence(points, 8)


def test_one_word_action_counts():
    from research.prose_race.context_live_audit import variants
    text = 'one two three four five'
    assert len(list(variants(text, 'insert', None))) == 6
    assert len(list(variants(text, 'delete', None))) == 5
    assert list(variants(text, 'original', None)) == [text]
