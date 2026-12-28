"""Independent checks for Gaussian, dynamic-programming and dictionary formulas."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal

from research.payload_tail import geometry as geom
from research.payload_tail.readers import (
    A, EDITS, K, M, Quadratic, linear, path_average, project, score,
)
from wassermark.fractional import read_rows


def enumerate_paths(w, s, same):
    m, n = w.shape[-2:]
    terms = [w[..., i, j].prod(axis=-1)
             for i in combinations(range(m), s)
             for j in combinations(range(n), s) if not same or i == j]
    return np.mean(terms, axis=0)


def test_arithmetic(rng):
    errors = {}

    def compare(name, a, b):
        err = float(np.max(np.abs(a-b)))
        if not np.allclose(a, b, atol=1e-10, rtol=1e-10):
            raise AssertionError((name, err))
        errors[name] = max(err, errors.get(name, 0))

    for m in range(2, 8):
        for n in range(2, 8):
            w = rng.uniform(.5, 1.5, (3, m, n))
            for s in range(1, min(m, n)+1):
                for same in ((True, False) if m == n else (False,)):
                    compare("dp", path_average(w, s, same=same), enumerate_paths(w, s, same))
    for m in EDITS:
        d = (m-1)*K
        fit = []
        test = rng.standard_normal((17, m, K))
        for _ in EDITS[m]:
            x = rng.standard_normal((500, d)) + rng.standard_normal(d)
            f = Quadratic.from_moments(len(x), x.sum(0), x.T @ x)
            z = project(test)
            normal = multivariate_normal(x.mean(0), .98*np.cov(x.T, bias=True)+.02*np.eye(d))
            control = normal.logpdf(z) - multivariate_normal(np.zeros(d), np.eye(d)).logpdf(z)
            compare("quadratic", f.apply(z), control)
            fit.append(f)
        compare("shift", score(test, fit), score(test+rng.normal(size=(len(test), 1, K)), fit))
        compare("linear", linear(test), np.array([read_rows(np.eye(m), t.T) for t in test]))
        compare("reflection_D", score(test, fit)[:, 1], score(test[:, ::-1, ::-1], fit)[:, 1])
    return errors


def test_books(rng, n=100000):
    output = {}
    for code in geom.BOOKS:
        w = geom.samples(rng, n, code)
        labels = rng.integers(M, size=n)
        rows = np.arange(n)
        rowwise_correlation = np.eye(M)[labels]
        if code == "pairs_plus_one":
            use = labels < 16
            rowwise_correlation[rows[use], (labels[use]+8) % 16] = -1
        if code == "simplex":
            rowwise_correlation = (M * rowwise_correlation - 1) / (M-1)

        error = []

        def check(actual, target):
            sd = np.sqrt(target*(1-target)/n)
            delta = abs(actual-target)
            if delta > 5*sd+1e-10:
                raise AssertionError((code, actual, target, delta, sd))
            error.append(float(delta / max(sd, 1e-10)))

        null = {}
        for alpha in A:
            threshold = geom.threshold(code, alpha)
            fp = np.sum(w.max(axis=1) > threshold)
            check(fp / n, alpha)
            null[alpha] = dict(threshold=float(threshold), fp=int(fp))
        for z in (-4.2, 1.8, 2.7, 3.8, 4.2):
            x = w + rowwise_correlation * (z-w[rows, labels])[:, None]
            x[rows, labels] = z
            top = x.argmax(axis=1) == labels
            check(np.mean(top), geom.correct(z, code))
            for alpha in A:
                accept = x.max(axis=1) > geom.threshold(code, alpha)
                check(np.mean(accept), geom.accepted(z, code, alpha))
                check(np.mean(top & accept), geom.joint(z, code, alpha))
        output[code] = {"n": n, "null": null, "comparisons": len(error), "max_se": max(error)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(62331)
    data = {"max_absolute_error": test_arithmetic(rng), "dictionaries": test_books(rng)}
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print("verified")


if __name__ == "__main__":
    main()
