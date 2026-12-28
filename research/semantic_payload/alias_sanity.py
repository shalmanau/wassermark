"""Independent checks for S6c, without natural language examples."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.integrate import quad

from .aliases import GroupBook, Index, conditional_outcome, fast_board, scan
from .books import N, Q, board
from .channel import tau


def direct(m, layers, d, alpha, a, h):
    # Independent reference, split the original u interval where it drops rapidly.
    r = (m-1)*layers
    b = np.clip((tau(m*layers, alpha)-a)/h, 0., 1.)
    limit = (1.-a)/(r*h)
    pts = [s*limit for s in (1., 5., 20., 60., 100.) if s*limit < b]
    v = quad(lambda u: d*(1.-u)**(d-1)*(1.-a-h*u)**r,
             0., b, points=pts, epsabs=1e-13, epsrel=1e-11)[0]
    return v


def sanity():
    start = time.process_time()
    seed, n, layers = 221742, 65536, 8
    rng = np.random.default_rng(seed)
    md = ms = 0.
    cases = 0
    for m in (256, 65536):
        for d in (1, 2, 8):
            for alpha in (.001, .01, 1.):
                t = tau(m*layers, alpha)
                for a, h in ((0., 1.), (0., 1./Q**N), (.4*t, .6*t),
                             (.2*t, .8*min(2*t, 1.)), (min(2*t, .8), 1./Q**N)):
                    obj = conditional_outcome(m, layers, alpha, a, h, d)
                    md = max(md, abs(obj.correct-direct(m, layers, d, alpha, a, h)))
                    best = a+h*rng.random((n, d)).min(axis=1)
                    other = -np.expm1(np.log1p(-rng.random(n))/((m-1)*layers))
                    for target, seq in [(obj.correct, (best <= t) & (best < other)),
                                        (obj.refuse, np.minimum(best, other) > t),
                                        (obj.wrong, (other <= t) & (other < best))]:
                        err = float(abs(seq.sum()-n*target))
                        delta = math.sqrt(n*target*(1.-target))
                        ms = max(ms, max(0., err-1.)/max(delta, 1.e-15))
                    cases += 1
    if md > 1.e-9 or ms > 6.:
        raise ArithmeticError((md, ms))
    checked = 0
    for k in (64, 256):
        x = rng.integers(Q, size=(k, layers, N), dtype=np.uint8)
        x[:7] = x[0, 0]
        table = GroupBook(x, rng.random(x.shape[:2]))
        idx = Index(table)
        for z in range(10):
            cost = rng.integers(10, 90, size=(N, Q))
            cost[np.arange(N), x[z, 0]] = 0
            if z == 1:
                cost[:] = 0
            grid = fast_board(cost)
            assert np.array_equal(grid.counts, board(cost).counts)
            for level in (.001, .01, 1.e-8, 1.):
                hit = scan(grid, table)
                assert idx.read(grid, level) == (hit if hit.pvalue <= level else None)
                checked += 1
    return dict(seed=seed, n=n, cases=cases, max_error=md, max_standard=ms,
                index_checks=checked, cpu_s=time.process_time()-start)


if __name__ == '__main__':
    data = sanity()
    print(data)
    Path(sys.argv[1]).write_text(json.dumps(data, indent=2)+'\n')
