"""Small independent exhaustive tests, no model files."""
from functools import reduce
from itertools import product
from operator import xor
from random import Random

from .codec import (CHECKS, SEEDS, Reader, choices, distance, eliminate, offset,
                    signature, solve, words)


def test_normalization_and_degenerate():
    text = 'Ёж опустил в тёплое озеро лапы, а потом выбежал на берег и скрылся в лесу.'
    for seed, check in product(SEEDS, CHECKS):
        reader = Reader(seed, check)
        for t in ['', ' ', '...?!', text + ' ' + text, 'Книга ' * 35, 'а б в г д е ё ж з и к']:
            assert reader(t) is None
        assert reader(text) == reader(' \n  '.join(reversed(words(text))))
        assert reader(text) == reader(text.lower().replace('ё', 'е').replace(',', ' !!! '))
    assert words('12_А-Ё! по́ле') == ['12', 'а', 'е', 'по', 'ле']
    assert words('Ёж ЕЖ Ａ９') == ['еж', 'еж', 'a9']
    assert distance([], ['word']) == 1
    assert distance(['A', 'B'], ['B', 'A']) == 2


def test_rank():
    rank, remainder = eliminate([0, 3, 5, 6, 8, 8])
    assert rank == 3
    assert [n for n in range(16) if not remainder(n)] == [0, 3, 5, 6, 8, 11, 13, 14]


def test_optimum():
    rng = Random(8391)
    names = ('a', 'b', 'c')
    for seed, k, channels, maximum in product(SEEDS, CHECKS, (1, 2, 3), (2, 4)):
        views = names[:channels]
        rows = [[({c: 0 for c in views}, 0)] +
                [({c: rng.randrange(2048) for c in views}, rng.randrange(7))
                 for _ in range(rng.randint(0, maximum-1))] for _ in range(7)]
        # Guarantee at least one reachable code, even when there are 33 constraints.
        forced = [rng.randrange(len(row)) for row in rows]
        base = {c: 7 ^ offset(seed) ^ reduce(xor, (rows[i][j][0][c] for i, j in enumerate(forced)), 0)
                for c in views}
        result = solve(base, rows, seed, k, views)
        optimum = {}
        for indices in product(*(range(len(row)) for row in rows)):
            output = {((base[c] ^ offset(seed) ^
                        reduce(xor, (rows[i][j][0][c] for i, j in enumerate(indices)), 0))
                       & ((1 << (k+4))-1)) for c in views}
            if len(output) != 1 or max(output) >= 16:
                continue
            value = output.pop()
            cost = (sum(x != 0 for x in indices), sum(rows[i][j][1] for i, j in enumerate(indices)),
                    sum(j*(4**i) for i, j in enumerate(indices)))
            optimum[value] = min(optimum.get(value, cost), cost)
        assert 7 in optimum
        assert [optimum[v][2] if v in optimum else -1 for v in range(16)] == result['masks']
        digits = choices(result['masks'][7])
        assert all(j < len(row) for j, row in zip(digits, rows))
        assert not any(digits[len(rows):])


def test_message():
    seed = SEEDS[0]
    suffix = 'один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать.'
    reader = Reader(seed, 0)
    assert reader(suffix) == (signature(words(suffix), seed)^offset(seed)) & 15
    assert reader(suffix) == reader('плюс ' + suffix + ' плюс')


def test_complete_strings_in_two_languages():
    """End-to-end check with literal outputs assembled independently of the reader."""
    seed = SEEDS[0]
    names = ('source', 'translated')
    pairs = {
        'source': [(f'Слово{i}.', f'Фраза{i}.') for i in range(15)],
        'translated': [(f'Word{i}.', f'Phrase{i}.') for i in range(15)]
    }
    reader = Reader(seed, 0)
    base = {ch:signature(words(' '.join(t[0] for t in pairs[ch])), seed) for ch in names}
    rows = [[({c:0 for c in names}, 0),
             ({c:signature(words(' '.join(pairs[c][i])), seed) for c in names}, 1)]
            for i in range(15)]
    solution = solve(base, rows, seed, 0, names)
    assert solution['rank'] == 8
    for target, code in enumerate(solution['masks']):
        assert code >= 0
        for channel in names:
            text = ' '.join(t[j] for t,j in zip(pairs[channel], choices(code), strict=True))
            assert reader(text) == target
            assert reader('\n\n'.join(text.split())) == target
    # If two views change identically and disagree initially, no number is reachable.
    duplicated = [[({'source':d['source'], 'translated':d['source']}, cost)
                   for d,cost in row] for row in rows]
    unequal = dict(source=base['source'], translated=base['source'] ^ 1)
    failure = solve(unequal, duplicated, seed, 0, names)
    assert failure['masks'] == [-1] * 16


def test_byte_multiplicities_and_optima():
    from .byte_codec import ByteReader, offset as byte_offset, solve_byte

    seed = SEEDS[0]
    assert ByteReader(seed)('') is None
    # Include coincident candidates, nontrivial high bits and inaccessible bytes.
    rows = []
    for i in range(5):
        d = (1 << i) | (1 << (i+8))
        rows.append([({'clean':0, 'mt':0}, 0), ({'clean':d,'mt':d}, 3),
                     ({'clean':d,'mt':d}, 1), ({'clean':(1 << i),'mt':(1 << i)}, 2)])
    base = {'clean':byte_offset(seed)^256, 'mt':byte_offset(seed)^256}
    masks, counts = solve_byte(base, rows, seed, ('clean','mt'))
    totals = [0]*256
    best = [None]*256
    for digits in product(range(4), repeat=len(rows)):
        actual = 256 ^ reduce(xor, (rows[i][j][0]['clean'] for i,j in enumerate(digits)), 0)
        if actual >= 256:
            continue
        totals[actual] += 1
        cost = (sum(x != 0 for x in digits), sum(rows[i][j][1] for i,j in enumerate(digits)),
                sum(j*(4**i) for i,j in enumerate(digits)))
        best[actual] = min(best[actual] or cost, cost)
    assert sum(totals) > sum(bool(x) for x in totals)
    assert counts == totals
    assert masks == [c[2] if c is not None else -1 for c in best]
