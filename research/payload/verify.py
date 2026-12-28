"""Synthetic S1 tests with no corpus access. Validates the conditional shortcut."""
from __future__ import annotations

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from wassermark import payload as p


DRAWS = 50_000
SEED = 38111
ALPHAS = (.01, .001)


def explicit(z, bits, code):
    """z contains raw independent template scores. Word zero was sent."""
    if code == "independent":
        return z.argmax(axis=1), z.max(axis=1)
    if code == "paired":
        # Explicitly enumerate every signed word, in numerical order.
        full = np.concatenate((z, -z[:, ::-1]), axis=1)
        return full.argmax(axis=1), full.max(axis=1)
    return (z < 0) @ (1 << np.arange(bits)), np.abs(z).sum(axis=1) / np.sqrt(bits)


def check(rng, bits, code, alpha):
    q = p.template_count(bits, code)
    draw = rng.standard_normal((DRAWS, q))
    _, mx = explicit(draw, bits, code)
    fp = int(np.sum(p.overall_pvalue(mx, bits, code) <= alpha))
    se = np.sqrt(alpha * (1-alpha) * DRAWS)
    null_z = float((fp - alpha * DRAWS) / se)
    if (null_z if code == "signs" else abs(null_z)) > 5:
        raise ArithmeticError("null tail discrepancy")
    # Simulate both small and large true scores, including opposite signs.
    truth = rng.uniform(-4.2, 4.2, DRAWS)
    if code == "signs":
        draw += ((truth / np.sqrt(bits)) - draw.mean(axis=1))[:, None]
    else:
        draw[:, 0] = truth
    words, score = explicit(draw, bits, code)
    accepted = p.overall_pvalue(score, bits, code) <= alpha
    bits_wrong = np.array([a.bit_count() / bits for a in range(1 << bits)])[words]
    observed = dict(fer=words != 0, ber=bits_wrong, detect=accepted, joint=accepted & (words == 0))
    predicted = p.conditional_rates(truth, bits, alpha, code,
                                    noise=rng.standard_normal((DRAWS, bits)))
    tests = {}
    for rate, value in observed.items():
        diff = value.astype(float) - predicted[rate]
        if code != "signs":
            # Use known conditional variance for Bernoulli events. For BER
            # this is an upper bound because a per-word fraction lies in [0,1].
            y = predicted[rate]
            se = np.sqrt(np.sum(y * (1-y))) / DRAWS
        else:
            se = diff.std(ddof=1) / np.sqrt(DRAWS)
        if abs(diff.mean()) > 5 * se + 1e-12:
            raise ArithmeticError(f"conditional {rate} discrepancy {bits=}, {code=}, {alpha=}, {diff.mean()=}, {se=}, {value.mean()=}")
        tests[rate] = dict(explicit=float(value.mean()), predicted=float(predicted[rate].mean()),
                           z=float(diff.mean()/se) if se > 1e-13 else 0.)
    return dict(bits=bits, code=code, alpha=alpha, fp=fp, null_z=null_z, conditional=tests)


def exchangeability(rng):
    # All order scores on a fixed set of four orthogonal rows.
    x = np.eye(4)
    perms = np.asarray(list(permutations(range(4))))
    g = rng.standard_normal((DRAWS, 6, 4))
    weights = p.basis(4)
    ballots = (weights.T @ x[perms]).reshape(len(perms), -1)
    winners = np.argmax(g.reshape(DRAWS, -1) @ ballots.T, axis=1)
    for i in range(64):
        live = p.encode(x, g[i:i+1], 0, 1)
        assert np.array_equal(live, perms[winners[i]])
    counts = np.bincount(winners, minlength=len(perms))
    prob = 1 / len(perms)
    z = abs(counts - DRAWS*prob) / np.sqrt(DRAWS*prob*(1-prob))
    assert np.max(z) <= 5
    pairs = int(np.sum(winners[::2] == winners[1::2]))
    repeated = []
    for _ in range(64):
        repeated.append(p.encode(x, g[:1], 0, 1))
    assert len(np.unique(repeated, axis=0)) == 1
    return dict(counts=counts.tolist(), max_abs_z=float(z.max()), pairs=DRAWS//2,
                fresh_equal=pairs, repeated_orders=64, unique_repeated=1)


def run():
    rng = np.random.default_rng(SEED)
    tests = [check(rng, b, code, alpha)
             for b in (1, 4, 8) for code in p.CODES for alpha in ALPHAS]
    return dict(seed=SEED, n=DRAWS, tests=tests, uniform=exchangeability(rng))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("output", type=Path)
    report = run()
    arg.parse_args().output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("S1 synthetic conditional, null and order checks passed.")
