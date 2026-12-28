"""Synthetic selection screen. No source language data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtri

from .residual import accounting, level, marginal, preserved


SEED = 873180
DRAWS = 65536
DIMENSION = 32


def geometry(k, style, rng):
    if style == 'independent':
        x = np.eye(DIMENSION)[:k]
    elif style == 'random':
        x = rng.normal(size=(k, DIMENSION))
    elif style == 'shared':
        x = rng.normal(size=(k, DIMENSION))
        x[:, 0] = 10.
    elif style == 'identical':
        x = np.broadcast_to(np.eye(DIMENSION)[0], (k, DIMENSION))
    else:
        raise ValueError(style)
    return x/np.linalg.norm(x, axis=1, keepdims=True)


def check(k, style, weighted):
    init, real, coins = [np.random.default_rng(s) for s in np.random.SeedSequence(
        [SEED, k, ('independent','random','shared','identical').index(style), int(weighted)]
    ).spawn(3)]
    p = 1./np.arange(1, k+1) if weighted else np.ones(k)
    p /= p.sum()
    a = level(p)
    x = geometry(k, style, init)
    g = real.normal(size=(DRAWS, DIMENSION))
    start = time.process_time()
    z = g@x.T
    best = z.argmax(axis=1)
    basic = time.process_time()-start
    start = time.process_time()
    choice = preserved(x, p, z, coins, a=a)
    extra = time.process_time()-start
    if np.any(choice.first & (best != choice.index)):
        raise ArithmeticError('preliminary answer was overwritten')
    for alpha in (a, .01, .001):
        if alpha > a:
            continue
        positive = z.max(axis=1) >= -ndtri(alpha)
        observed = z[np.arange(DRAWS), choice.index] >= -ndtri(alpha)
        if np.any(positive != observed):
            raise ArithmeticError('upper tail changed')
    control = marginal(choice.index, p)
    stats = accounting(choice, p, a)
    if not control['within'] or abs(stats['extra']-stats['predicted']) > .03:
        raise ArithmeticError('empirical check failed')
    return dict(k=k, style=style, weighted=weighted, a=a, raw=marginal(best, p),
                preserved=control, cost=stats, raw_seconds=basic, additional_seconds=extra)


def run():
    start = time.process_time()
    rows = []
    for k in (2, 3, 8, 16, 32):
        for style in ('independent', 'random', 'shared', 'identical'):
            for weighted in (False, True):
                rows.append(check(k, style, weighted))
        print('completed k', k, flush=True)
    stats = dict(cases=len(rows), calls=len(rows)*DRAWS, discrepancies=0,
                 max_standard=max(r['preserved']['standard_max'] for r in rows),
                 max_tv=max(r['preserved']['tv'] for r in rows),
                 max_raw_tv=max(r['raw']['tv'] for r in rows),
                 max_cost_error=max(abs(r['cost']['extra']-r['cost']['predicted']) for r in rows),
                 max_extra=max(r['cost']['max_extra'] for r in rows),
                 max_trials=max(r['cost']['max_proposals'] for r in rows))
    return dict(protocol='43f9e1e', seed=SEED, draws=DRAWS, dimension=DIMENSION,
                rows=rows, summary=stats, cpu_s=time.process_time()-start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.parse_args().out.write_text(json.dumps(run(), indent=2, allow_nan=False)+'\n')
