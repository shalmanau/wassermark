"""Numerical null and the finite entropy identity, before replaying Fast trajectories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import entr

from . import reader

N = 20_000
SEED = 49213
CASES = (
    (1, 1, 3, 5, 1, 2, 1, 1),
    (1, 1, 1, 1, 1, 1, 1, 1),
    (6, 2, 7, 2, 3, 1, 2, 2, 5, 1, 2),
    (3, 3, 3, 3, 3, 3, 3, 3, 3, 3),
)


def entropy_check(rng):
    largest = 0.
    for _ in range(1000):
        s = float(rng.random())
        u = rng.dirichlet(np.ones(int(rng.integers(1, 10))))
        v = rng.dirichlet(np.ones(int(rng.integers(1, 10))))
        r = np.r_[s*u, (1.-s)*v]
        def info(x):
            return float(entr(x).sum()-1+x@x)
        predicted = float(entr([s, 1.-s]).sum()-s*(1.-s)*(u@u+v@v))
        actual = info(r)-s*info(u)-(1.-s)*info(v)
        if min(actual, predicted) < -1e-14:
            raise ArithmeticError('negative information cost')
        largest = max(largest, abs(predicted-actual))
    return largest


def check():
    rng = np.random.default_rng(SEED)
    values = []
    for lengths in CASES:
        # Deliberately use repeated word forms so A and B have many shared cells.
        ids = [token for i, n in enumerate(lengths)
               for token in ([10 if i else 1]+[2]*(n-1))]
        for prev in (False, True):
            rows = reader.tape(ids, {10}, len(lengths), prev)
            table = sorted(set(rows.base+rows.minus+rows.plus))
            targets = np.empty((N, 2))
            for start in range(0, N, 500):
                u = rng.random((500, len(table)))
                clocks = np.stack((-np.log(u), -np.log1p(-u)), axis=1)
                def field(cells):
                    return clocks[:, :, [table.index(v) for v in cells]]
                base, joint = reader.word_scores(rows, field)
                targets[start:start+len(u)] = np.column_stack(
                    [2.*np.min(t, axis=1) for t in (base, joint)])
            item = dict(lengths=lengths, previous=prev, cells=len(table))
            for alpha in (.01, .001):
                count = (targets <= alpha).sum(axis=0)
                if (count > N*alpha + 4*np.sqrt(N*alpha*(1-alpha))).any():
                    raise ArithmeticError('null frequency check failed')
                item[str(alpha)] = dict(base=int(count[0]), scan=int(count[1]))
            values.append(item)
    return dict(seed=SEED, trials=N, rows=values, kl_max_error=entropy_check(rng))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.parse_args().out.write_text(json.dumps(check(), indent=2, allow_nan=False)+'\n')
