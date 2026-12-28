"""Small timing and clean rank-collision audit for all five supported lengths."""

import argparse
from math import expm1, factorial, log1p
from pathlib import Path
import time

import numpy as np

from wassermark.live_mark import _assignment
from wassermark.rank17 import ranks_for_book
from .canonical_data import save


def check_length(m):
    # The exact-assignment test is only a comparator, never a fallback in S1e.
    size = factorial(m) if m <= 9 else (
        (2 if m % 2 == 0 else 1) * factorial(m//2) * factorial(m-m//2))
    inputs = np.random.default_rng([38236, m])
    book = np.random.default_rng(2027).standard_normal((17, 6, 384))
    clean_ties = full_ties = 0
    accepted = []
    times = []
    for i in range(12+256):
        x = inputs.standard_normal((m, 384)).astype(np.float32)
        if i < 12:
            orders = _assignment(x, book).orders
            for target, order in enumerate(orders):
                start = time.process_time_ns()
                p, done = ranks_for_book(x[order], book)
                times.append((time.process_time_ns()-start)/1e6)
                if (not done[target] or p.min() != p[target] or p[target] > .001 or
                        abs(p[target] - 17/size) > 1e-14):
                    raise ArithmeticError("the transmitted order should have rank 1")
                tied = np.flatnonzero(p == p.min())
                collisions = np.flatnonzero((orders == order).all(axis=1))
                if not set(collisions).issubset(tied):
                    raise ArithmeticError("unexpected full match outside minimum rank")
                clean_ties += int(len(tied) > 1)
                full_ties += int(len(collisions) > 1)
        else:
            start = time.process_time_ns()
            p, done = ranks_for_book(x, book)
            times.append((time.process_time_ns()-start)/1e6)
            accepted.append(p.min() <= .01)
    return dict(n=m, size=size, min_p=17/size, exact_min_bonferroni=17/factorial(m),
                tied_first_fresh=-expm1(16*log1p(-1/size)),
                tied_full_fresh=-expm1(16*log1p(-1/factorial(m))),
                sent=12*17, tied_first=clean_ties, tied_full=full_ties,
                null=len(accepted), null_alarm=int(sum(accepted)),
                median_ms=float(np.median(times)), p95_ms=float(np.quantile(times, .95)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    started = time.process_time()
    rows = []
    for count in range(8, 13):
        summary = check_length(count)
        print(summary, flush=True)
        rows.append(summary)
    save(path, dict(rows=rows, cpu_s=time.process_time()-started, book_seed=2027, input_seed=38236))
