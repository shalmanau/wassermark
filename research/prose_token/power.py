"""Finite green mask thresholds and idealized short-reply power calculations."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scipy.optimize import brentq
from scipy.special import rel_entr
from scipy.stats import binom, hypergeom

from wassermark.prose_token import VOCAB


def divergence(p, q):
    return float(rel_entr(p, q) + rel_entr(1-p, 1-q))


def upper(alpha, information):
    """Data-processing upper bound on power when the joint KL is known."""
    if not 0 < alpha < 1 or not 0 <= information < math.inf:
        raise ValueError("Invalid FPR or divergence")
    if information >= -math.log(alpha):
        return 1.
    return float(brentq(lambda p: divergence(p, alpha)-information, alpha, 1.))


def threshold(n, alpha, vocab=VOCAB):
    if not 0 < n < vocab or not 0 < alpha < 1:
        raise ValueError("Expected 0 < distinct types < vocab and 0 < alpha < 1")
    green = vocab//2
    tail = lambda k: float(hypergeom.sf(k-1, vocab, green, n))
    kmax = min(n, green)
    if tail(kmax) > alpha:
        return None, 0.
    low, high = 0, kmax
    while low+1 < high:
        k = (low+high)//2
        if tail(k) <= alpha:
            high = k
        else:
            low = k
    return high, tail(high)


def point(n, alpha):
    k, fpr = threshold(n, alpha)
    return dict(n_types=n, nominal=alpha, min_green=k, achieved_fpr=fpr,
                independent_green_power={str(p): float(binom.sf(k-1, n, p)) if k else 0.
                                         for p in (.55, .6, .65, .7, .75)})


def report():
    sizes = [4, 6, 7, 8, 9, 10, 12, 16, 20, 24, 32, 48, 64, 80, 96, 100, 128, 160, 192]
    return dict(vocab=VOCAB, green=VOCAB//2, points=[point(n, alpha)
                for n in sizes for alpha in (.01, .001)],
                information=[dict(alpha=a, target_power=t, min_nats=divergence(t, a))
                             for a in (.01, .001) for t in (.5, .8, .9, .95)])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path)
    p.add_argument('--types', type=int)
    args = p.parse_args()
    output = report() if args.types is None else [point(args.types, a) for a in (.01, .001)]
    text = json.dumps(output, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text+'\n')
    else:
        print(text)
