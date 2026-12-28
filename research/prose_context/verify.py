"""Small independent simulation checks required before evaluating real texts."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from research.contrast.batch_controls import verify as verify_baselines
from .core import choose, m_k, mean_score, means, optimal_mean, polar, read, split_text, unit
from .prepare import write_json


def enumerate_means(y, mode):
    n, k, d = y.shape
    out = np.zeros((n, k, k, d))
    counts = np.zeros((n, k, k, 1))
    for js in itertools.product(range(k), repeat=n):
        values = read(y[np.arange(n), js][None], mode)[0]
        for i, j in enumerate(js):
            left = js[i-1] if i else slice(None)
            out[i, left, j] += values[i]
            counts[i, left, j] += 1
    return out / counts


def verify():
    verify_baselines()
    assert split_text("Dr. Brown arrived. Is he here? “Yes!”") == (
        "Dr. Brown arrived.", "Is he here?", "“Yes!”")
    assert split_text("Über 5.000 Personen. Heute!") == ("Über 5.000 Personen.", "Heute!")
    assert split_text("") == ()
    rng = np.random.default_rng(91106)
    summary = dict(draws=60000, errors={}, cases=[])
    n, d = 3, 7
    for case, k in (("general", 2), ("general", 4), ("duplicate", 4), ("rank0", 4)):
        x = unit(rng.normal(size=(n, k, d)))
        y = unit(x + rng.normal(size=x.shape) * 0.3)
        if case == "duplicate":
            x[1, 0] = x[1, 1]
            y[1, 0] = y[1, 1]
            x[0, 3] = x[0, 2]
        if case == "rank0":
            x[:] = x[:, 0:1].copy()
        h = np.eye(k) - 1/k
        for mode in ("two", "past", "diff", "raw"):
            a = means(x, mode)
            frame = polar(a)
            cov = (frame.direction @ frame.direction.swapaxes(-1, -2) +
                   frame.complement @ frame.complement.swapaxes(-1, -2))
            errors = dict(covariance=float(np.max(np.abs(cov - h))),
                          conditional=float(np.max(np.abs(a - enumerate_means(x, mode)))),
                          optimum=abs(optimal_mean(a) - mean_score(frame, a)))
            for key, error in errors.items():
                assert error < 1e-9, (mode, case, key, error)
                summary["errors"][key] = max(summary["errors"].get(key, 0), error)
            if mode != "two":
                continue
            stat = []
            draws = summary["draws"]
            counts = np.zeros(k**n)
            for _ in range(draws // 1000):
                g = rng.normal(size=(1000, n, d))
                noise = rng.normal(size=(1000, n, k))
                idx = choose(frame, g, noise)
                counts += np.bincount(np.ravel_multi_index(idx.T, (k,)*n), minlength=len(counts))
                u = read(y[np.arange(n), idx], mode)
                stat.extend(np.einsum("bid,bid->b", g, u) / np.sqrt(n))
            theory = mean_score(frame, enumerate_means(y, mode))
            observed = float(np.mean(stat))
            joint_z = np.max(np.abs(counts - draws/k**n)) / np.sqrt(draws/k**n*(1 - 1/k**n))
            mean_z = abs(theory - observed) / (np.std(stat, ddof=1) / np.sqrt(draws))
            assert mean_z <= 5, (case, "mean", mean_z)
            assert joint_z <= 5, (case, "law", joint_z)
            summary["cases"].append(dict(case=case, k=k, m_k=m_k(k), joint_z=float(joint_z),
                                         mean_z=float(mean_z), theory=theory, empirical=observed))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summary = verify()
    write_json(parser.parse_args().output, summary)
    print(summary)
