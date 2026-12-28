"""S1r checks against exhaustive orders and independent Gaussian projections."""
from __future__ import annotations

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from wassermark import payload as p


DRAWS = 50_000


def z_stat(hits, expected):
    value = np.broadcast_to(np.asarray(expected), (DRAWS,))
    # Exact for Bernoulli, conservative for bounded per-word fractions.
    err = np.sum(hits - value)
    scale = np.sqrt(np.sum(value*(1-value)))
    if abs(err) > 5 * scale + 1e-10:
        raise ArithmeticError(f"synthetic discrepancy: {err=}, {scale=}")
    return float(err / scale) if scale > 1e-10 else 0.


def group_check(rng):
    # Enumerate a proper subgroup independently of the block algorithm.
    n = 6
    items = np.arange(n)
    perms = np.asarray([a for a in permutations(items) if np.all((items-a)%2 == 0)
                        or np.all((items-a)%2 == 1)])
    assert len(perms) == p.rank_size(n, "alternating")
    table = np.eye(n)[perms].reshape(len(perms), -1)
    assert np.array_equal(perms[0], items)
    y = rng.normal(size=(DRAWS, n, 6))
    cost = p.basis(n) @ y.transpose(0, 2, 1)
    scores = cost.reshape(DRAWS, -1) @ table.T
    ranks = np.count_nonzero(scores >= scores[:, :1], axis=1)
    assert all(r == p.order_rank(a, "alternating") for a, r in zip(cost[:100], ranks[:100]))
    counts = np.bincount(ranks, minlength=len(perms)+1)[1:]
    z = [z_stat(ranks == k, 1/len(perms)) for k in range(1, len(perms)+1)]
    return dict(order=len(perms), counts=counts.tolist(), max_abs_z=float(np.max(np.abs(z))))


def sphere(rng):
    report = []
    for m in (6, 8, 9, 12):
        y = rng.standard_normal((DRAWS, m, 6))
        scores = p.spherical_scores(y)
        np.testing.assert_allclose(scores[:128], -p.spherical_scores(-y[:128]), atol=1e-10)
        values = {a: z_stat(ndtr(-scores) <= a, a) for a in (.01, .001, .5)}
        report.append(dict(m=m, mean=float(scores.mean()), sd=float(scores.std()), z=values))
    return report


def dictionary(rng, size, alpha, both):
    width, bits = 8, 4
    ranks = rng.integers(1, size+1, size=(DRAWS, width))
    # Active template is pair zero. Other priorities and ranks independent.
    priorities = rng.uniform(size=ranks.shape)
    h = p.rank_cutoff(alpha, size, bits, both_nulls=both)
    expected_null = p.rank_pvalue(h, size, bits)
    signed = np.minimum(ranks, size + 1 - ranks)
    alarm = signed.min(axis=1) <= h
    result = dict(size=size, h=h, alpha=alpha, both=both, null=expected_null,
                  fp=int(alarm.sum()), null_z=z_stat(alarm, expected_null))
    # Inject target ranks with realistic small values and many competitor ties.
    ranks[:, 0] = rng.integers(1, min(size//2, max(8, h*2))+1, size=DRAWS)
    ranks[::4, 0] = size+1-ranks[::4, 0]
    signed = np.minimum(ranks, size+1-ranks)
    chosen = (signed + priorities).argmin(axis=1)
    plus = ranks[np.arange(DRAWS), chosen] <= size//2
    word = np.where(plus, chosen, 2*width-1-chosen)
    accepted = signed.min(axis=1) <= h
    observed = dict(fer=word != 0, ber=np.array([w.bit_count()/bits for w in word]),
                    detect=accepted, joint=accepted & (word == 0))
    predicted = p.conditional_rank_rates(ranks[:, 0], size, bits, alpha, both_nulls=both)
    result["checks"] = {k: z_stat(obs, predicted[k]) for k, obs in observed.items()}
    return result


def verify():
    rng = np.random.default_rng(38119)
    return dict(trials=DRAWS, group=group_check(rng), sphere=sphere(rng),
                dictionary=[dictionary(rng, size, alpha, both)
                            for size, alpha in ((72,.4), (720,.1), (362880,.01), (1036800,.001))
                            for both in (True, False)])


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("target", type=Path)
    target = arg.parse_args().target
    target.write_text(json.dumps(verify(), indent=2, allow_nan=False) + "\n")
    print("S1r rank, tie, false-alarm and spherical checks passed.")
