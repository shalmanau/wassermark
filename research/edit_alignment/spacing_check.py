"""Independent check of the exponential scan using a normalized spacing law."""
from __future__ import annotations

import argparse
import json
from math import comb, exp, lgamma, log
from pathlib import Path

from scipy.integrate import quad
from scipy.special import betainc, gammaincc, gammainccinv

from wassermark.exp_scan import scan_sf


def spacing_sf(m, u):
    """Tail of the largest of m+1 adjacent m-spacings from 2m-1 uniform points."""
    if u <= .5:
        return 1.
    if u >= 1:
        return 0.
    x = 1-u
    endpoints = 2*betainc(m, m, x)
    if m == 1:
        return float(endpoints)
    crossed = exp(log((m-1)*comb(2*m-1, m)) + m*log(x) + log(2*u-1) + (m-2)*log(u))
    return float(endpoints + crossed)


def integrated_sf(m, t):
    log_norm = lgamma(2*m)

    def integrand(r):
        density = exp((2*m-1)*log(r)-r-log_norm)
        return spacing_sf(m, t/r)*density

    mid, _ = quad(integrand, t, 2*t, epsabs=1e-14, epsrel=1e-12)
    return float(mid + gammaincc(2*m, 2*t))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    checks = []
    for m in (1, 2, 3, 5, 10, 30, 128, 300):
        for p in (.9, .5, .05, .01, .001, 1e-5):
            t = float(gammainccinv(m, p))
            direct = integrated_sf(m, t)
            analytic = float(scan_sf(m, t))
            checks.append(dict(m=m, single_tail=p, integral=direct, poisson=analytic,
                               error=abs(direct-analytic)))
    peak = max(x["error"] for x in checks)
    if peak >= 1e-10:
        raise AssertionError(max(checks, key=lambda x: x["error"]))
    answer = dict(cases=len(checks), max_absolute_error=peak, checks=checks)
    args.out.write_text(json.dumps(answer, indent=2, allow_nan=False)+"\n")
    print(len(checks), peak)


if __name__ == "__main__":
    main()
