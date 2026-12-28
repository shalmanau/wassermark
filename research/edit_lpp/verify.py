"""Independent arithmetic, indexing and level checks for B1b."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import gammainccinv, gammaln

from research.edit_lpp.reader import CAP, PAIRS, field, gram, lpp_sf, peak, rows


def integral(m, t):
    width = min(3, m-2)
    a = abs(m-5)+1

    def density(x):
        return math.exp((a-1)*math.log(x)-x-gammaln(a))

    def p(i, x):
        z = x-a
        return (1., -z/math.sqrt(a), (z*z-2*z-a)/math.sqrt(2*a*(a+1)))[i]

    h = np.zeros((width, width))
    for i in range(width):
        for j in range(width):
            h[i, j] = quad(lambda x: p(i, x)*p(j, x)*density(x), t, np.inf,
                           epsabs=1e-13, epsrel=1e-12)[0]
    return h, 1-np.linalg.det(np.eye(width)-h)


def matrices():
    gram_err = sf_err = 0.
    for m in (3, 4, 5, 7, 30, 128, 300):
        for p in (.99, .5, .01, .001, 1e-6):
            t = gammainccinv(m, p)
            h, sf = integral(m, t)
            a, b, c, d, e, f = gram(m, t)
            actual = np.array([[a, b, c], [b, d, e], [c, e, f]])[:len(h), :len(h)]
            gram_err = max(gram_err, float(np.max(np.abs(h-actual))))
            sf_err = max(sf_err, abs(sf-float(lpp_sf(m, t))))
    if max(gram_err, sf_err) > 1e-9:
        raise AssertionError((gram_err, sf_err))
    return dict(gram_error=gram_err, sf_error=float(sf_err))


def full_dp(y):
    m = y.shape[-1]
    d = np.zeros((3, m-2))
    for r in range(3):
        for c in range(m-2):
            prior = max(d[r-1, c] if r else 0., d[r, c-1] if c else 0.)
            d[r, c] = prior + y[r, c+r]
    return d[-1, -1]


def geometry(rng):
    errors = []
    total = 0
    for m in range(3, 14):
        y = rng.exponential(size=(3, m))
        paths = [sum(y[0, :i])+sum(y[1, i:j])+sum(y[2, j:])
                 for i, j in combinations(range(1, m), 2)]
        if len(paths) != math.comb(m-1, 2):
            raise AssertionError("incorrect number of splits")
        errors += [abs(max(paths)-full_dp(y)), abs(max(paths)-peak(*y, m))]
        total += len(paths)

    class Synthetic:
        def uniform(self, index, token):
            if index < 0:
                raise AssertionError("negative source index")
            return float(cells[index, token])

    n = 19
    cells = rng.uniform(.001, .999, size=(n+2*CAP, n))
    for ids in (list(range(n)), [0]*n, [i//3 for i in range(n)]):
        raw = field(Synthetic(), ids)
        parts, lengths, valid = rows(raw)
        for ix, shifts in enumerate(PAIRS[valid]):
            m = int(lengths[ix])
            a, b = 0, 0
            for r in range(3):
                if r:
                    a += max(0, shifts[r-1])
                    b += max(0, -shifts[r-1])
                for j in range(m):
                    v = cells[a+j, ids[b+j]]
                    errors.append(abs(parts[r][1, ix, j]+math.log1p(-(v-2.**-53))))
            if not (a+m == n+sum(shifts) and b+m == n):
                raise AssertionError("misaligned final edge")
    if max(errors) > 1e-11:
        raise AssertionError(max(errors))
    return dict(paths=total, cell_and_score_max_error=float(max(errors)))


def simulation(rng, n=65536):
    report = {}
    alpha = np.array([.01, .001])
    tol = 5*np.sqrt(alpha*(1-alpha)/n)
    for m in (3, 4, 7, 30, 128):
        counts = np.zeros((2, len(alpha)), dtype=int)
        for _ in range(n//512):
            y = rng.exponential(size=(3, 512, m))
            # For shifts (-1,-1) and identical IDs every row uses the same
            # address at each j, while each complete path still has m independent terms.
            for k, tables in enumerate((y, (y[0], y[0], y[0]))):
                p = lpp_sf(m, peak(*tables, m))
                counts[k] += (p[:, None] <= alpha).sum(axis=0)
        if np.any(np.abs(counts[0]/n-alpha) > tol) or np.any(counts[1]/n-alpha > tol):
            raise AssertionError((m, counts))
        report[m] = dict(independent=counts[0].tolist(), repeated=counts[1].tolist())
    return dict(levels=alpha.tolist(), n=n, cases=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    checks = dict(arithmetic=matrices(), geometry=geometry(np.random.default_rng(71213)),
                  simulation=simulation(np.random.default_rng(71211)))
    args.out.write_text(json.dumps(checks, indent=2, allow_nan=False)+"\n")
    print(checks)


if __name__ == "__main__":
    main()
