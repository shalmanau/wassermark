"""Fresh random message books, exact score histograms and semantic role screen."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np


BITS = (8, 16)
ALPHAS = (.01, .001)
ALPHABETS = (2, 4, 8, 11, 16, 32)
ERRORS = (0., .05, .1, .2, .3)
LIMIT = 160


def _check(m, alpha):
    if type(m) is not int or m < 1 or not 0. < alpha <= 1.:
        raise ValueError('bad number of messages or false-positive budget')


def tau(m, alpha):
    _check(m, alpha)
    return 1. if alpha == 1. else -math.expm1(math.log1p(-alpha)/m)


def family_tail(m, p):
    if p == 1.:
        return 1.
    return -math.expm1(m*math.log1p(-p))


def coefficient(m, alpha):
    _check(m, alpha)
    return family_tail(m, alpha/m)/alpha


@dataclass(frozen=True)
class Outcome:
    correct: float
    wrong: float
    refuse: float


def averaged_rank(m, alpha, a, h):
    """Average over other book entries and all tie-breakers. Smaller cost wins."""
    if a < 0. or h <= 0. or a+h > 1.+1.e-12:
        raise ValueError('invalid rank interval')
    t = tau(m, alpha)
    through = h if alpha == 1. else min(h, max(0., t-a))
    passed = through/h
    if m == 1:
        return Outcome(passed, 0., 1.-passed)
    if a >= 1. or through == 0.:
        success = 0.
    else:
        fraction = min(1., through/(1.-a))
        # Stable for an atom much smaller than the unit roundoff at 1.
        damp = family_tail(m, fraction)/(m*fraction) if fraction else 1.
        success = math.exp((m-1)*math.log1p(-a))*passed*damp
    refuse = (1.-passed)*((1.-alpha)**((m-1.)/m))
    wrong = 1.-refuse-success
    if wrong < -1.e-11 or wrong > alpha+1.e-11:
        raise ArithmeticError('inconsistent wrong-word probability')
    return Outcome(success, max(0., wrong), refuse)


def cost_histogram(costs):
    """Count all plans exactly by their additive integer cost, including ties."""
    hist = [1]
    total = 1
    for row in costs:
        if len(row) == 0 or any(not isinstance(x, (int, np.integer)) or x < 0 for x in row):
            raise ValueError('role costs must be nonnegative integers')
        nxt = [0]*(len(hist)+int(max(row)))
        for x in row:
            for i, count in enumerate(hist):
                nxt[int(x)+i] += count
        hist = nxt
        total *= len(row)
    if sum(hist) != total:
        raise ArithmeticError('lost plans')
    return hist


def intervals(hist):
    total = sum(hist)
    a = 0
    for count in hist:
        yield (a/total, count/total)
        a += count


def hamming(n, q):
    return [math.comb(n, k)*(q-1)**k for k in range(n+1)]


def errors(n, e):
    return [math.comb(n, k)*e**k*(1.-e)**(n-k) for k in range(n+1)]


def model(n, q, m, alpha, e):
    """Exact finite q-ary symmetric observations and upper envelope from §2."""
    if n < 1 or q < 2 or not 0. <= e <= 1.-1./q:
        raise ValueError('invalid symmetric channel')
    hist = hamming(n, q)
    truth = errors(n, e)
    success = wrong = reject = forced = limit = 0.
    for (a, h), mass in zip(intervals(hist), truth, strict=True):
        if not mass:
            continue
        out = averaged_rank(m, alpha, a, h)
        success += mass*out.correct
        wrong += mass*out.wrong
        reject += mass*out.refuse
        forced += mass*averaged_rank(m, 1., a, h).correct
        limit += mass*min(1., max(0., (alpha/m-a)/h))
    if abs(success+wrong+reject-1.) > 1.e-9:
        raise ArithmeticError('missing probability')
    if not coefficient(m, alpha)*limit-1.e-9 <= success <= limit+1.e-9:
        raise ArithmeticError('violation of envelope')
    ber = (1.-min(1., forced))*m/(2.*(m-1)) if m > 1 else 0.
    return dict(correct=success, wrong=wrong, refuse=reject, bound=limit,
                forced=forced, forced_ber=ber)


def direct(n, q, m, alpha, e, *, correction):
    """Correct returns under hard bounded-distance decoding with disjoint balls."""
    k = 0
    while q**k < m:
        k += 1
    if not 1 <= k <= n or correction and (q != 11 or n > q):
        raise ValueError('unsupported direct code')
    radius = (n-k)//2 if correction else 0
    budget = alpha*q**n/m
    accepted = correct = 0.
    for d, (mass, count) in enumerate(zip(errors(n, e), hamming(n, q), strict=True)):
        if d > radius:
            break
        take = min(1., max(0., (budget-accepted)/count))
        accepted += take*count
        correct += take*mass
    return dict(k=k, radius=radius, correct=correct, null=accepted*m/q**n)


def smoke():
    # The independent-book bound is attained with a noiseless sixteen-state channel.
    exact = model(2, 4, 4, .25, 0.)
    assert abs(exact['correct']-coefficient(4, .25)) < 1.e-12
    erased = model(3, 5, 16, .01, .8)
    assert abs(erased['correct']-.01/16) < 1.e-12
    return dict(tight=exact, erased=erased)


def run():
    start = time.process_time()
    tiny = smoke()
    rows, principal = [], []
    for q in ALPHABETS:
        for b in BITS:
            m = 2**b
            for alpha in ALPHAS:
                for e in ERRORS:
                    first = None
                    for n in range(1, LIMIT+1):
                        z = model(n, q, m, alpha, e)
                        if z['correct'] >= .95:
                            first = n
                            break
                    rows.append(dict(q=q, b=b, alpha=alpha, e=e,
                                first_95=first, at_length=first or LIMIT, **z))
                    if q == 11:
                        n = 10
                        row = dict(n=n, q=q, b=b, alpha=alpha, e=e,
                                   **model(n, q, m, alpha, e),
                                   rs=direct(n, q, m, alpha, e, correction=True),
                                   direct=direct(n, q, m, alpha, e, correction=False))
                        principal.append(row)
                        print(b, alpha, e, 'iid %.5f, max %.5f, RS %.5f, raw %.5f, n95 %s' %
                              (row['correct'], row['bound'], row['rs']['correct'],
                               row['direct']['correct'], first), flush=True)
    primary, = [r for r in principal if r['b'] == 16 and r['alpha'] == .01 and r['e'] == .10]
    return dict(protocol='8fa90b6', max_length=LIMIT, smoke=tiny, screen=rows,
                principal=principal, passed=primary['correct'] >= .85,
                cpu_s=time.process_time()-start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.parse_args().out.write_text(json.dumps(run(), indent=2, allow_nan=False)+'\n')
