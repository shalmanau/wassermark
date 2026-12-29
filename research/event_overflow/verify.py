"""Exact checks for S37. Run before the archived or simulated evaluation."""
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from wassermark import event_code as ec, event_polynomial as rs
from . import reader as s


HERE = Path(__file__).parent


def overlaps():
    base = ec.intervals(2, "insert")
    result = {}
    for n in range(3, 9):
        other = ec.intervals(n, "insert")
        def overlap(assignment):
            total = 0
            for i, (a, b) in enumerate(base):
                lo, hi = other[3*assignment[i//3] + i % 3]
                total += max(lo, a) < min(hi, b)
            return total
        result[n] = max(map(overlap, permutations(range(n), 2)))
    assert result == {3: 2, 4: 3, 5: 3, 6: 2, 7: 3, 8: 4}
    ordinary, subsets, fee = ec.full_plan(*s.SHAPE)
    assert subsets == (3,) and result[3] < 3
    assert all(result[n] < 6-e for n, e in ordinary)
    assert ordinary == ((4, 2), (5, 1), (6, 0))
    return dict(maximum=result, old_fee=fee)


def exact_hist():
    # Deliberately use the actual encoder to build all six columns separately.
    values = np.asarray([rs.encode(2, slot, rs.INSERT_PRIME) for slot in range(s.M)])
    np.testing.assert_array_equal(values.T, s.coefficients())
    observed = s.agreement_counts(values.T, s.P)
    assert observed == s._production_counts()
    # Full ordered histogram, not just its cardinality. Also check the truncated
    # last block by fixing t=0,3 and a source with c=0, b=35.
    mask = (values == values[35*41]) @ (1 << np.arange(6))
    summary = Counter(map(int, mask))
    assert summary[1+8] == 39 and summary[63] == 1
    largest = []
    for i, j in s.PAIRS:
        sizes = np.bincount(values[:, i]*41 + values[:, j])
        largest.append(int(sizes.max()) - 1)
    assert largest == [39]*15
    raw = [int(np.bincount(values[:, i]).max()) - 1 for i in range(6)]
    assert raw == [1604]*6
    terms = [Fraction(2*(s.M-1), (185*184)**3), Fraction(41**2-1, 185**3*184**2),
             Fraction(39, (185*184)**2)]
    assert max(terms) == terms[-1]
    full = tuple((i,)*3 for i in range(4))
    p_one, p_two = s.probabilities(full, s.Q, s.M, observed)
    assert Fraction(10*s.M, (s.Q*(s.Q-1))**3) < p_one < Fraction(1, 10**7)
    return dict(messages=s.M, agreements=[observed[i] for i in (0, 1, 3)],
                maximum_unique=str(p_one), maximum_unique_value=float(p_one),
                conflict_on_disjoint=str(p_two), conflict_value=float(p_two),
                one_revelation_upper=[str(t) for t in terms], attained_value=float(terms[-1]),
                marked_slot=35*41, attaining_mask=9, attaining_rivals=summary[9])


def _map(book, word):
    return tuple(tuple(book[i][row[i]] for i in range(3)) for row in word)


def _small_book(raw):
    return tuple((tuple(map(int, w[:3])), tuple(int(x)+2 for x in w[3:])) for w in raw)


def toy():
    """Compare the counting and conditional formulas with all 24^3 keys.

    q=4 has two hidden locations per interval. Synthetic words satisfy the only
    required distance property. Include different simultaneous overlap masks.
    """
    books = (
        _small_book(["000000", "011011", "101101", "110110"]),
        _small_book(["000000", "111111"]),
        _small_book(["000000", "001111"]),
        _small_book(["000000", "101111"]),
    )
    keys = tuple(product(permutations(range(4)), repeat=3))
    tested = conditional = 0
    for book in books:
        words = tuple(a+b for a, b in book)
        counts = s.agreement_counts(np.asarray(words).T, 2)
        direct = Counter(sum((a == b) << j for j, (a, b) in enumerate(zip(u, v)))
                         for u, v in permutations(words, 2))
        assert tuple(direct[i] for i in range(64)) == counts
        emitted = tuple(tuple(frozenset(_map(key, row)) for row in book) for key in keys)
        true = book[0]
        conditioned = [y for key, y in zip(keys, emitted) if _map(key, true) == true]
        assert len(conditioned) == 8
        # Exact null check with and without repeated triples and crossing roles.
        x, y = true
        a, b = book[1]
        shapes = (true+book[1], (y, a, b, x), (x, y, a, a), true+true, (x,)*4,
                  (x, y, (0, 1, 2), (3, 2, 1)), (x, y, (1, 1, 1), (3, 3, 3)),
                  (x, y, (2, 3, 3), (0, 1, 1)), (x, a, x, a))
        for rows in shapes:
            rowset = set(rows)
            events = Counter(sum(pair <= rowset for pair in obs) for obs in emitted)
            assert max(events) <= 2
            actual = tuple(Fraction(events[k], len(keys)) for k in (1, 2))
            assert actual == s.probabilities(rows, 4, len(book), counts)
            tested += 1
        # Conditional on the original pair: all 64^2 ordered additions.
        # Independently enumerate the unused hidden values in every role.
        for u, v in product(product(range(4), repeat=3), repeat=2):
            rows = set((*true, u, v))
            actual = sum(any(pair <= rows for pair in hidden[1:]) for hidden in conditioned)
            predicted = Fraction()
            if len(rows) == 4 and s._compatible(u, v):
                for c, d in ((u, v), (v, u)):
                    if s._compatible(c, y) and s._compatible(d, x):
                        same = tuple(w == z for w, z in zip(c+d, x+y))
                        rivals = sum(tuple(w == z for w, z in zip(word, x+y)) == same
                                     for word in words[1:])
                        fresh_roles = sum(not (same[i] and same[i+3]) for i in range(3))
                        predicted += Fraction(rivals, 2**fresh_roles)
            assert predicted == Fraction(actual, 8)
            conditional += 1
    return dict(books=len(books), keys=len(keys), visible_profiles=tested,
                conditional_profiles=conditional, keys_per_revelation=8)


def run():
    report = dict(overlaps=overlaps(), polynomial=exact_hist(), toy=toy())
    print(json.dumps(report, indent=2))
    (HERE/"verify.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    run()
