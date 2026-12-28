"""Public simulation streams. Equality in the first table can be checked directly."""
from __future__ import annotations

import numpy as np

SEEDS = (2027, 2039, 2053)
REPS = 256
ALPHAS = (.01, .001)


def fixed(seed, length, d=384):
    return np.random.default_rng([57301, seed]).standard_normal((length, d))


def tables(index, seed, length, d=384):
    g = np.empty((REPS+1, length, d))
    g[0] = fixed(seed, length, d)
    np.random.default_rng([57300, index, seed]).standard_normal(out=g[1:])
    return g


def controls(index, seed, m):
    rng = np.random.default_rng([57302, index, seed])
    return (rng.integers(2, size=(REPS+1, m)), rng.integers(2, size=REPS+1),
            rng.integers(2, size=(REPS+1, m)))
