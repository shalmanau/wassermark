"""T1s. Uniform stationary clocks, exact conditional simulation and limiting power."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaincc, gammainc, gammaincc
from scipy.stats import binom, poisson

ALPHAS = (0.01, 0.001)
METHODS = ("L", "min", "order3", "Q", "Q_from_counts", "C", "whole_min")


def batch(rng, n, v, size, mode="conditional"):
    """Generate completed sum, next intervals on the support, and minimum off support."""
    labels = rng.integers(v, size=(size, n))
    rows = np.arange(size)
    if mode == "direct":
        # Poisson superposition. Retain the latest completion time for each type.
        times = rng.exponential(size=labels.shape).cumsum(axis=1) / v
        completed = np.zeros((size, v))
        counts = np.zeros((size, v), dtype=int)
        for t in range(n):
            completed[rows, labels[:, t]] = times[:, t]
            counts[rows, labels[:, t]] += 1
        next_w = times[:, -1:] - completed + rng.exponential(size=counts.shape)
        off = np.where(counts == 0, next_w, np.inf).min(axis=1)
        next_w[counts == 0] = np.inf
        return counts, completed.sum(axis=1), next_w, off
    if mode not in ("conditional", "null"):
        raise ValueError(mode)

    # Work in O(n) per row even for impractically large v.
    last = labels[:, -1:].copy()
    labels.sort(axis=1)
    first = np.ones_like(labels, dtype=bool)
    first[:, 1:] = labels[:, 1:] != labels[:, :-1]
    slot = first.cumsum(axis=1) - 1
    counts = np.zeros_like(slot)
    np.add.at(counts, (rows[:, None], slot), 1)
    last_idx = np.where(labels == last, slot, -1).max(axis=1)
    j = slot[:, -1] + 1
    t = rng.gamma(n, size=size)
    w = rng.exponential(size=counts.shape)
    off = rng.exponential(size=size) / np.maximum(v - j, 1)
    if mode == "conditional":
        ages = (t / v)[:, None] * (-np.expm1(-rng.exponential(size=w.shape) / np.maximum(counts, 1)))
        ages[rows, last_idx] = 0
        ages[counts == 0] = 0
        w += ages
        off += t / v
        c = t * (j / v) - ages.sum(axis=1)
    else:
        c = t
    w[counts == 0] = np.inf
    off[j == v] = np.inf
    return counts, c, w, off


def q_test(j, w, h):
    """Lower tail for a mixture of Gamma(k,1), filling the atom by the minimum."""
    h = np.broadcast_to(h, j.shape)
    u = -np.expm1(-w)
    q = np.log(np.maximum(1, h[:, None] / u)).sum(axis=1)
    p = np.exp(-j * w.min(axis=1))
    take = q > 0
    if not take.any():
        return p, 0.
    h, j, q = (x[take] for x in (h, j, q))
    mu = (j * h).max()
    cut = min(j.max(), int(np.ceil(mu + 12 * np.sqrt(mu + 1) + 32)))
    k = np.arange(cut + 1)
    probs = binom.pmf(k, j[:, None], h[:, None])
    # Bound any omitted tail conservatively by its full binomial mass.
    residual = binom.sf(cut, j, h)
    p[take] = np.minimum(
        1, probs[:, 0] + (probs[:, 1:] * gammainc(k[1:], q[:, None])).sum(axis=1) + residual
    )
    return p, float(residual.max())


def pvalues(n, v, counts, c, w, off):
    j = (counts > 0).sum(axis=1)
    smallest = np.partition(w, 2, axis=1)[:, :3]
    mn = smallest.min(axis=1)
    l = np.where(counts > 0, w, 0).sum(axis=1)
    third = betaincc(3, np.maximum(j-2, 1), -np.expm1(-smallest.max(axis=1)))
    third[j < 3] = 1.
    known, e1 = q_test(j, w, -np.expm1(-n / v))
    est = (counts * (counts - 1)).sum(axis=1) / j
    blind, e2 = q_test(j, w, -np.expm1(-est))
    p = np.stack((gammaincc(j, l), np.exp(-j * mn), third, known, blind,
                  gammainc(n, c), np.exp(-v * np.minimum(mn, off))), axis=1)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    return p, max(e1, e2)


def arithmetic():
    n, v, r = 32, 64, 8192
    q = (1-1/v) ** n
    j = v * (1-q)
    theory = np.array([j, n-(v-1)*(1-q), j+v-1-(v+n-1)*q])
    out = {"n": n, "v": v, "r": r, "theory_J_C_L": theory.tolist()}
    rng = np.random.default_rng(72901)
    for mode in ("direct", "conditional"):
        count, c, w, _ = batch(rng, n, v, r, mode)
        vals = np.stack(((count > 0).sum(axis=1), c, np.where(count > 0, w, 0).sum(axis=1)))
        est = vals.mean(axis=1)
        se = vals.std(axis=1, ddof=1) / np.sqrt(r)
        z = (est - theory) / se
        assert np.max(np.abs(z)) < 5
        out[mode] = {"estimate": est.tolist(), "se": se.tolist(), "z": z.tolist()}
    return out


def evaluate(n, v, samples=8192, null=False):
    rng = np.random.default_rng(72903 if null else [72907, n, v])
    p, omitted = [], 0.
    for i in range(0, samples, 256):
        block = batch(rng, n, v, min(samples-i, 256), "null" if null else "conditional")
        cur, tail = pvalues(n, v, *block)
        p.append(cur)
        omitted = max(omitted, tail)
    p = np.concatenate(p)
    out = dict(n=n, v=v, samples=samples, max_omitted_mass=omitted)
    for alpha in ALPHAS:
        yes = (p <= alpha).astype(int)
        hits = yes.sum(axis=0)
        if null:
            assert max(hits) <= alpha*samples + 5*np.sqrt(samples * alpha * (1-alpha))
        diffs = {}
        for a, b in ((1, 0), (3, 1), (4, 1)):
            paired = yes[:, a] - yes[:, b]
            diffs[METHODS[a] + "-" + METHODS[b]] = {
                "gain": float(paired.mean()), "se": float(paired.std(ddof=1) / np.sqrt(samples)),
                "wins": int((paired > 0).sum()), "losses": int((paired < 0).sum())}
        out[str(alpha)] = {"hits": dict(zip(METHODS, hits.tolist())), "paired": diffs}
    return out


def limits(tau, alpha):
    x = -np.log(alpha)
    if tau <= x:
        return {"min": alpha*np.exp(tau/2), "Q": alpha*np.exp(tau/2)}
    k = np.arange(1, 257)
    assert poisson.sf(256, tau) < 1e-14

    def cdf(q, mu, rate):
        return np.exp(-mu) + poisson.pmf(k, mu) @ gammainc(k, q*rate)

    z = brentq(lambda q: cdf(q, tau, 1) - alpha, 0, max(128, tau*3))
    return {"min": np.exp(-(x*x)/(2*tau)), "Q": cdf(z, tau/2, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checks = arithmetic()
    null = evaluate(256, 8192, 65536, True)
    results, errors = [], []
    for n in (64, 256, 1024):
        for tau in (.5, 4, 8, 16, 32):
            res = evaluate(n, int(n*n / tau))
            res["tau"] = tau
            for a in ALPHAS:
                cur = res[str(a)]
                cur["limits"] = limits(tau, a)
                if n == 1024:
                    errors.extend(abs(cur["hits"][k]/res["samples"] - v)
                                  for k, v in cur["limits"].items())
            print(n, tau, res["0.01"]["hits"], flush=True)
            results.append(res)
    by_tau = {r["tau"]: r["0.01"]["paired"] for r in results if r["n"] == 1024}
    gates = {"min_vs_L": by_tau[8]["min-L"]["gain"] >= .10,
             "Q_vs_min": by_tau[16]["Q-min"]["gain"] >= .03,
             "max_limit_error": float(max(errors)), "limit_match": bool(max(errors) <= .05)}
    print(gates)
    data = {"arithmetic": checks, "null": null, "results": results, "gates": gates}
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
