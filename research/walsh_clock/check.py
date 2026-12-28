"""Independent direct search for S5 and a held-out-key diagnostic."""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from wassermark.clock_race import Classes
from wassermark.walsh_clock import B, Q, WEIGHTS, WalshClock, scores
from wassermark.wordcode import words


DIRECT_PARITY = np.fromiter((bin(i).count('1') % 2 for i in range(1 << 16)), dtype=np.uint8)


def direct(symbols, rows, bits, *, single=False):
    """Enumerate all messages. No transform and no material from the true message."""
    messages = np.arange(1 << bits, dtype=np.uint16)
    result = np.zeros(1 << bits, dtype=np.int64)
    for y, matrix in zip(symbols, rows):
        t = np.full(1 << bits, y, dtype=np.uint8)
        for j, a in enumerate(matrix):
            t ^= DIRECT_PARITY[messages & a] << j
        result += t >> (B-1) if single else WEIGHTS[t]
    return result


def independence():
    """Exhaustively check b=2, k=3 and all ordered distinct message pairs."""
    count = 0
    for m, n in itertools.permutations(range(8), 2):
        pairs = Counter()
        for u, a1, a2 in itertools.product(range(4), range(8), range(8)):
            def image(t):
                return u ^ ((t & a1).bit_count() % 2 + 2*((t & a2).bit_count() % 2))
            pairs[image(m), image(n)] += 1
        if len(pairs) != 16 or set(pairs.values()) != {16}:
            raise AssertionError('Dependent message images')
        count += 1
    return count


def controls():
    rng = np.random.default_rng(55032)
    rows = []
    for bits, n in ((8, 17), (8, 128), (16, 128)):
        y = rng.integers(0, Q, size=n, dtype=np.uint16)
        a = rng.integers(0, 1 << bits, size=(n, B), dtype=np.uint16)
        tic = time.process_time()
        expected = direct(y, a, bits)
        t1 = time.process_time()-tic
        times = []
        for j in range(7):
            tic = time.process_time()
            actual = scores(y, a, bits)
            times.append(time.process_time()-tic)
            if not np.array_equal(expected, actual):
                raise AssertionError('Different search objective')
        t2 = float(np.median(times))
        rows.append(dict(bits=bits, n=n, direct_ms=1000*t1, walsh_ms=1000*t2,
                         speedup=t1/t2, candidates=len(actual)))
    if rows[-1]['speedup'] < 2:
        raise AssertionError('No material acceleration')
    return dict(speed=rows, independent_pairs=independence())


def wilson(hits, n):
    z = 1.959963984540054
    p = hits/n
    a = z*z/n
    w = z*math.sqrt((p*(1-p)+a/4)/n)
    return [(p+a/2-w)/(1+a), (p+a/2+w)/(1+a)]


NULL_TEXT = (
    'At dawn the sky was clear and a line of small clouds lay over the hills. '
    'The children measured the temperature of the water before and after the rain. '
    'They left their notebooks on the wooden table and closed the window. '
    'Утром небо было ясным, а над холмами тянулась узкая полоса облаков. '
    'Ребята измерили температуру воды до и после дождя. '
    'Они оставили тетради на деревянном столе и закрыли окно.'
)


def null(classes, bits, n=8192):
    rng = np.random.default_rng([55033, bits])
    ps = []
    times = []
    counts = classes.histogram(NULL_TEXT)
    from wassermark.walsh_clock import decide
    for _ in range(n):
        reader = WalshClock(classes, rng.bytes(32), bits=bits)
        tic = time.process_time()
        symbols, rows = reader.tables(counts)
        values = scores(symbols, rows, bits)
        d = decide(values, units=len(symbols), types=len(counts), count_words=len(words(NULL_TEXT)))
        times.append(time.process_time()-tic)
        ps.append(d.p)
    results = {}
    for alpha in (.01, .001):
        x = int(np.count_nonzero(np.array(ps) <= alpha))
        results[str(alpha)] = dict(hits=x, denominator=n, wilson95=wilson(x, n))
    return dict(terms=sum(counts.values()), classes=len(counts), median_ms=1000*float(np.median(times)),
                results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    checks = controls()
    print(checks, flush=True)
    classes = Classes(Tokenizer.from_file(str(args.tokenizer)))
    checks['null'] = {str(k): null(classes, k) for k in (8, 16)}
    print(checks['null'], flush=True)
    args.out.write_text(json.dumps(checks, indent=2)+'\n')
