from collections import Counter
import itertools
from math import factorial

import numpy as np
import pytest

from wassermark import wide_list as w


@pytest.mark.parametrize("n", [10, 11, 12, 13, 14, 15, 21, 24])
@pytest.mark.parametrize("key", [2027, b"example for S4"])
def test_public_api(n, key):
    items = [f"Фраза {i} о поездке из Минска." for i in range(n)]
    for ranker in (None, lambda x: float(len(x))):
        writer = w.WideList(key, ranker)
        reader = w.WideList(key, ranker)
        for label in [0, 1, 127, 256] + ([257, 65536, 65792] if n >= 13 else []):
            value, bits = w._parse(label)
            out = writer.encode(items, value=value, bits=bits)
            assert Counter(out) == Counter(items)
            assert writer.encode(items[::-1], value=value, bits=bits) == out
            hit = reader.decode(out, alpha=.001)
            assert hit.detected and hit.value == value and hit.bits == bits
            assert hit.p == w.exact_p(n, corrected=False)
            for i in range(n):
                y = out.copy()
                y[i] = out[(i+1) % n] if i % 2 else "Arbitrary new content."
                hit = reader.decode(y, soft=False, alpha=.01)
                assert hit.detected and hit.value == value and hit.bits == bits
                assert hit.p <= w.exact_p(n)
                assert n == 10 or (n == 13 and bits == 16) or hit.p <= .001


def test_rejections():
    x = list("abcdefghijklmn")
    channel = w.WideList(5)
    for value, bits in [(65536, 16), (-1, 8), (256, 8), (0, 0), (0, 4), (True, 8), (None, 8)]:
        with pytest.raises(ValueError):
            channel.encode(x, value, bits)
    for bad in [x[:9], x + x, x + [" A "], x + [""], "abcdefghijklmn"]:
        with pytest.raises(ValueError):
            channel.encode(bad)
    with pytest.raises(ValueError):
        channel.encode(x[:12], 0, 16)
    with pytest.raises(ValueError):
        channel.decode(x, alpha=0)
    with pytest.raises(ValueError):
        w.WideList(123, lambda item: np.nan).encode(x)
    assert channel.encode(x) == channel.encode(x, None, 0)
    assert channel.encode(x, 0) != channel.encode(x, 0, 16)
    assert channel.encode(x, 500) == channel.encode(x, 500, 16)


@pytest.mark.parametrize("n", range(2, 9))
def test_exact_distribution(n):
    def area(pi):
        return sum(abs(i - value) for i, value in enumerate(pi)) // 2

    counts = Counter(area(x) for x in itertools.permutations(range(n)))
    assert w._footrule(n) == tuple(itertools.accumulate(counts[i] for i in range(max(counts) + 1)))
    shifts = set()
    for i, j in itertools.product(range(n), repeat=2):
        a = list(range(n))
        a.insert(j, a.pop(i))
        shifts.add(tuple(a))
    assert len(shifts) == w._ball(n)
    for d in range(n*n//4 + 1):
        assert w._intersection(n, d) == sum(area(x) <= d for x in shifts)


def test_book_matches_direct_and_is_invertible():
    for n in range(10, 25):
        assert w._footrule(n)[-1] == factorial(n)
        assert w._layout(n)[1] >= w._size(n)
        book = w._book(n)
        for label in [0, 1, w._size(n)-1, w._size(n)//2]:
            assert np.array_equal(book[label], w._code(n, label))
            assert w._index(book[label]) == label


def test_no_soft_false_certainty():
    n = 12
    label = 23
    x = w._code(n, label)
    y = x.copy()
    y[[0, 1, 10, 11]] = y[[1, 0, 11, 10]]
    assert not w._read(y, 1., False).detected
    hit = w._read(y, 1., True)
    assert (hit.value, hit.bits) == w._parse(label)
    assert hit.mode == "approximate"
    p = w._size(n) * (w._ball(n) + w._footrule(n)[2] - w._intersection(n, 2)) / factorial(n)
    assert w.exact_p(n) < hit.p == p
    reject = w._read(y, np.nextafter(p, 0.), True)
    assert not reject.detected and reject.bits is None
    assert (reject.guess_value, reject.guess_bits) == (hit.value, hit.bits)


def test_soft_against_scalar_bruteforce():
    rng = np.random.default_rng(11668)
    for n in (10, 12, 13, 14, 24):
        book = w._book(n)
        y = rng.permutation(n)
        while w._hard(y)[0] is not None:
            y = rng.permutation(n)
        # Inverse-position distance, independent implementation.
        d = np.abs(np.argsort(book, axis=1) - np.argsort(y)).sum(axis=1) // 2
        k = len(d)
        sizes = np.where(np.arange(k) < 257, 257, 65536)
        costs = [int(s) * (w._footrule(n)[int(x)] - w._intersection(n, int(x)))
                 for s, x in zip(sizes, d)]
        cost = min(costs)
        expected = costs.index(cost) if costs.count(cost) == 1 else None
        index, p, _ = w._soft(y)
        assert index == expected
        assert p == min(1., (k*w._ball(n)+(2 if n >= 13 else 1)*cost)/factorial(n))


def _lis(x):
    from bisect import bisect_left
    ends = []
    for v in x:
        k = bisect_left(ends, v)
        if k == len(ends):
            ends.append(v)
        else:
            ends[k] = v
    return len(ends)


@pytest.mark.parametrize("m", range(4, 9))
def test_ulam_balls(m):
    histogram = Counter(m - _lis(pi) for pi in itertools.permutations(range(m)))
    for e in range(3):
        assert w._ulam_ball(m, e) == sum(histogram[i] for i in range(e+1))


@pytest.mark.parametrize("m", [9, 10, 11])
def test_drop_reader_against_every_template(m):
    rng = np.random.default_rng([541120, m])
    ch = w.WideList(2027)
    for it in range(4):
        ranks = rng.permutation(m)
        if it:
            n = max(m, 10)
            code = w._code(n, [0, 256, 91][it-1])
            r = np.argsort(code)[ch._positions[n]]
            ranks = np.argsort(r[:m])
        labels = set()
        for n in range(max(m, 10), m+2):
            for label, code in enumerate(w._book(n)):
                relative = np.argsort(code)[ch._positions[n]]
                for keep in itertools.combinations(range(n), m):
                    if _lis(relative[np.array(keep)][ranks]) >= n-1:
                        labels.add(label)
        assert labels == w._candidate_labels(ch._positions, ranks)


@pytest.mark.parametrize("n,d", [(12, 1), (13, 1), (20, 2), (24, 2)])
def test_compressed_distances(n, d):
    ranks = np.random.default_rng(632).permutation(n-d)
    tau = w.WideList(2039)._positions[n]
    y = w._drop_distances(tau, ranks)
    for label in [0, 44, 131, 256]:
        pi = np.argsort(w._code(n, label))[tau]
        scores = []
        for keep in itertools.combinations(range(n), n-d):
            values = pi[np.array(keep)][ranks]
            relative = np.argsort(np.argsort(values))
            scores.append(np.abs(relative - np.arange(n-d)).sum()//2)
        assert y[label] == min(scores)


@pytest.mark.parametrize("n", [10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 23, 24])
def test_edits_never_substitute_message(n):
    rng = np.random.default_rng([541122, n])
    channel = w.WideList(2053)
    budget = 1 if n < 20 else 2
    inputs = [f"Label {i:03d}" for i in range(n)]
    for label in [0, 1, 256] + ([257, 65792] if n >= 13 else []):
        value, bits = w._parse(label)
        written = channel.encode(inputs, value, bits)
        chosen = rng.choice(n, budget, replace=False)
        for d in range(budget+1):
            rows = written.copy()
            for i in chosen[d:]:
                rows[i] = rows[0] if i % 2 else "Arbitrary new words"
            rows = [item for i, item in enumerate(rows) if i not in chosen[:d]]
            ranks = channel._order(rows, writing=False, allow_drop=True)
            assert label in w._candidate_labels(channel._positions, ranks)
            result = channel.decode_edits(rows)
            assert result.reason == "ambiguous" or (
                result.detected and (result.value, result.bits) == (value, bits)
            )


def test_search_masses():
    assert w._masses(12) == (257, 257*(122+13), 257*122+65793*13)
    assert w._masses(13) == (65793, 65793+257*(144+14), 65793*(145+14))
    assert max(w._masses(m)[2]/factorial(m) for m in range(9, 25)) < .01


def test_pure_drop_tier_uses_whole_family():
    assert w._pure_drop_mass(13) == 65793 + 257*158 + 65536*14
    assert w._pure_drop_mass(13) / factorial(13) < .001 < w._masses(13)[2] / factorial(13)
    for m in range(9, 25):
        a, b, d = w._masses(m)
        assert 0 <= a <= b <= w._pure_drop_mass(m) <= d
    for n in (13, 14, 20, 24):
        c = w.WideList(541128)
        label = 1200
        source = [f"Position {i:02d}" for i in range(n)]
        rows = c.encode(source, *w._parse(label))
        for d in range(1, (2 if n >= 20 else 1)+1):
            read = rows[:-d]
            ranks = c._order(read, writing=False)
            assert w._pure_drop(c._positions, ranks, label)
            hit = c.decode_edits(read, alpha=.001)
            if hit.mode == "corrected":
                assert hit.p == w._pure_drop_mass(n-d)/factorial(n-d)
                assert hit.detected == (n > 13)
