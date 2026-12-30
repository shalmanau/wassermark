from fractions import Fraction
from itertools import combinations
import math
from random import Random

import pytest

from wassermark.meaning_select import (
    Choice, capacity, select,
    _box, _cheap_paths, _coset, _dynamic, _edges, _grouped, _join, _split,
)
from wassermark.word_payload import BinaryBasis


def _paths(choices):
    """Literal powerset oracle, independent of the interval search code."""
    for k in range(len(choices) + 1):
        for subset in combinations(range(len(choices)), k):
            timeline = sorted((choices[j] for j in subset), key=lambda c: c.start)
            if all(a.end <= b.start for a, b in zip(timeline, timeline[1:])):
                yield subset


def _evaluate(choices, subset, width):
    mask = value = 0
    cost = Fraction(0)
    for i in subset:
        c = choices[i]
        value ^= c.delta
        cost += Fraction(c.cost)
        mask |= 1 << i
    return value & ((1 << width) - 1), (cost, len(subset), mask)


def _check(choices, target, width, answer):
    assert answer is not None
    assert tuple(sorted(set(answer))) == answer
    ordered = sorted((choices[i] for i in answer), key=lambda c: c.start)
    assert all(x.end <= y.start for x, y in zip(ordered, ordered[1:]))
    got, _ = _evaluate(choices, answer, width)
    assert got == target


def test_empty_touching_duplicate_and_redundant_choices():
    assert capacity(()) == 0.
    assert select([], 0, 0) == ()
    assert select([], 1, 1) is None
    choices = [
        Choice(2, 4, 2, 1.), Choice(0, 2, 1, 1.), Choice(1, 3, 3, 4.),
        Choice(0, 2, 5, 0.), Choice(4, 5, 4, 0.),
    ]
    assert select(choices, 3, 2) == (0, 3)
    assert select(choices, 3, 3) == (0, 3, 4)
    assert select(choices, 0, 3) == ()
    assert capacity(choices) == math.log2(len(list(_paths(choices))))
    assert capacity([Choice(0, 1, 0, 0.)] * 127) == 7.
    assert capacity([Choice(i, i + 1, 1, 1.) for i in range(2000)]) == 2000.
    assert select([Choice(0, 2, 1, 1.), Choice(1, 3, 2, 1.)], 3, 2) is None


def test_overlaps_across_a_split_require_the_boundary_sweep():
    # The cheapest left contribution ends too late. Its more expensive
    # counterpart must survive until the first right interval is considered.
    choices = [Choice(0, 7, 1, 1.), Choice(1, 3, 1, 2.), Choice(3, 5, 2, 1.),
               Choice(8, 10, 2, 5.)]
    rows = _edges(choices, 2)
    assert _join(rows, 2, 3)[1] == (1 << 1) | (1 << 2)
    assert select(choices, 3, 2) == (1, 2)


def test_exact_methods_match_exhaustive_search_under_random_conflicts():
    rng = Random(88021)
    for test in range(48):
        n = 1 + test % 14
        width = 1 + test % 7
        choices = []
        for _ in range(n):
            start = rng.randrange(0, 2 * n)
            choices.append(Choice(start, start + rng.randrange(1, 7), rng.getrandbits(9),
                                  rng.choice((0., .1, .2, .5, 1., 1.5, 2.))))
        rng.shuffle(choices)
        paths = list(_paths(choices))
        assert capacity(choices) == math.log2(len(paths))
        optimal = {}
        for subset in paths:
            value, score = _evaluate(choices, subset, width)
            if value not in optimal or score < optimal[value][0]:
                optimal[value] = score, subset
        rows = _edges(choices, width)
        basis = BinaryBasis()
        for c in rows:
            basis.add(c.delta, c.index)
        cost, split = _split(rows)
        expected = min(max(len(list(_paths(rows[:i]))), len(list(_paths(rows[i:]))))
                       for i in range(len(rows) + 1))
        assert cost == expected
        for target in range(1 << width):
            exact = optimal.get(target)
            expected = exact[1] if exact else None
            assert select(choices, target, width) == expected
            remainder, point = basis.reduce(target)
            coset = None if remainder or not rows else _coset(rows, basis, point)
            if not rows and not target:
                coset = (0, 0)
            for solution in (_join(rows, split, target), _dynamic(rows, target), coset):
                if solution is None:
                    assert exact is None
                else:
                    assert solution[1] == exact[0][2]


def test_best_first_path_order_visits_each_admissible_subset_once():
    rng = Random(8642)
    for n in range(1, 13):
        choices = []
        for i in range(n):
            start = rng.randrange(12)
            choices.append(Choice(start, start + rng.randrange(1, 6), 1 << i,
                                  rng.choice((0., 1., 2., 4.))))
        rows = _edges(choices, n)
        expected = {}
        for subset in _paths(rows):
            price = sum(rows[j].price for j in subset)
            mask = sum(rows[j].flag for j in subset)
            expected[mask] = price
        got = list(_cheap_paths(rows, 1 << n))
        assert len(got) == len(expected)
        assert [p for p, _, _ in got] == sorted(expected.values())
        assert all(mask == value and expected[mask] == p for p, value, mask in got)


def test_exact_at_32_bits_of_paths():
    choices = [Choice(i, i + 1, d << (2 * i), 1.) for i in range(16) for d in (1, 2, 3)]
    assert capacity(choices) == 32.
    assert _split(_edges(choices, 32))[0] == 65536
    assert select(choices, (1 << 32) - 1, 32) == tuple(range(2, 48, 3))


def test_affine_boxes_restore_supported_multivalued_choices():
    # Four alternatives forming a plane which does not include zero.
    group = [Choice(0, 1, d, 1.) for d in (1, 2, 4, 7)]
    origin, directions, mapping = _box(_edges(group, 3))
    assert origin in (1, 2, 4, 7) and len(directions) == 2
    assert {origin, origin ^ directions[0], origin ^ directions[1],
            origin ^ directions[0] ^ directions[1]} == set(mapping) - {0}
    choices = [Choice(i, i + 1, d << (2 * i), 1.) for i in range(24) for d in (1, 2, 3)]
    target = (1 << 48) - 1
    assert _grouped(_edges(choices, 48), target, 48)
    chosen = select(choices, target, 48)
    assert chosen == tuple(range(2, 72, 3))


def test_large_search_with_fewer_positions_than_target_bits():
    rng = Random(123)
    choices = [Choice(i, i + 1, rng.getrandbits(48), rng.choice((.25, 1., 2.)))
               for i in range(32) for _ in range(3)]
    target = rng.getrandbits(48)
    answer = select(choices, target, 48)
    _check(choices, target, 48, answer)
    assert select(choices, target, 48) == answer


def test_high_width_validation_and_low_bits():
    rng = Random(905)
    rows = [Choice(i, i + 1, rng.getrandbits(1024), 1.) for i in range(2000)]
    target = rng.getrandbits(300)
    _check(rows, target, 300, select(rows, target, 300))
    assert select([Choice(0, 1, (1 << 1050) | 3, 1.)], 3, 1024) == (0,)


def test_invalid_arguments():
    for args in ((1, 1, 7, 1.), (1, 0, 1, 1.), (1, 2, -1, 2.), (0, 1, 5, -1),
                 (0, 2, 3, float("nan")), (0, 2, 3, float("inf"))):
        with pytest.raises(ValueError):
            Choice(*args)
    for target, width in ((-1, 3), (0, -1), (8, 3), (1, 0), (1., 2)):
        with pytest.raises(ValueError):
            select([], target, width)
