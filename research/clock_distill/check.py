"""Arithmetic checks before any T2 efficacy calculation."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from research.clock_distill.reader import MASS, EDGES, CUTS, Profile, controls, null_tail, tape_cell
from research.clock_distill.teacher import interval_mass
from wassermark.clock_race import ClockRace


def check_tables(rng):
    # Three distinct predictive shapes with closed-form CDFs.
    profile = Profile({(): 10000*interval_mass(np.array([0.]), np.array([.5]))[0],
                       (1,): 1e5*MASS, (2,): 2e4*np.diff(np.r_[0., EDGES**12, 1.])})
    simple = [profile.row((j,)) for j in (0, 1, 2)]
    tail = null_tail(simple)
    exact = np.zeros_like(tail)
    for indices in itertools.product(range(len(MASS)), repeat=3):
        value = sum(r[b] for r,b in zip(simple, indices, strict=True))
        exact[value] += np.prod(MASS[list(indices)])
    exact = exact[::-1].cumsum()[::-1]
    err = np.max(np.abs(tail-exact))
    assert err < 1e-12
    mixed = simple*11
    size = 65536
    cells = rng.integers(1<<52, size=(size,len(mixed)))
    bins = np.searchsorted(CUTS, cells, side="right")
    total = sum(r[b] for r, b in zip(mixed, bins.T, strict=True))
    p = null_tail(mixed)[total]
    rates = {}
    for alpha in (.01, .001):
        hits = int((p <= alpha).sum())
        assert hits <= size*alpha + 5*np.sqrt(size*alpha*(1-alpha))
        rates[str(alpha)] = [hits, size]
    assert np.max(abs(interval_mass(np.zeros(1), np.ones(1))[0] - MASS)) < 1e-14
    return {"max_tail_error":float(err), "null":rates}


def check_clocks(rng):
    # Repeated two-way races with varying masses.
    n = 32768
    raw = rng.exponential(size=(n, 2))
    remaining = raw.copy()
    ages = np.zeros_like(raw)
    rc = np.arange(n)
    hits, expected, actual_time, predicted_time, stored = [], [], [], [], []
    for p0 in (.99, .1, .95, .4, .78, .5):
        rate = np.array([p0, 1.-p0])
        t = remaining / rate
        i = t.argmin(axis=1)
        duration = t[rc, i]
        values = raw[rc, i]
        assert np.allclose(values, ages[rc, i] + rate[i]*duration)
        hits.append((values >= np.log(2)).astype(float))
        expected.append(interval_mass(ages[rc,i],rate[i])[:,0])
        actual_time.append(values)
        stored.append((i, rate))
        remaining -= duration[:,None]*rate
        ages += duration[:,None]*rate
        ages[rc, i] = 0.
        raw[rc, i] = rng.exponential(size=n)
        remaining[rc, i] = raw[rc, i]

    # Reconstruct the means from the winner sequence without actual race times.
    means = np.zeros((n, 2))
    for i, rate in stored:
        means += rate
        predicted_time.append(means[rc, i].copy())
        means[rc, i] = 0.
    out = {}
    for name, a, b in (("completed",actual_time,predicted_time),("u_le_half",hits,expected)):
        delta = np.asarray(a).mean(axis=0) - np.asarray(b).mean(axis=0)
        se = delta.std(ddof=1)/np.sqrt(n)
        assert abs(delta.mean()) < 5*se
        out[name] = dict(repeats=n, observed=float(np.mean(a)), predicted=float(np.mean(b)), se=float(se))
    return out


def check_address(rng):
    key = rng.bytes(32)
    race = ClockRace(None,key)
    for i in range(512):
        code = f"tag{i%11}".encode()
        cell = tape_cell(key, code, i)
        assert abs(race.event(code,i) + np.log((cell+.5)*2**-52)) < 1e-12
    for edge in CUTS:
        assert np.searchsorted(CUTS, edge - 1, side="right")+1 == np.searchsorted(CUTS, edge, side="right")
    assert CUTS[0] == 1<<51 and CUTS[-1]==(1<<52)-(1<<36)
    assert controls([(b"c",0,())],np.array([0]))["F"] == 1.
    return {"checked_addresses":512, "dyadic_boundaries":len(CUTS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(73711)
    result = check_tables(rng) | check_clocks(rng) | check_address(rng)
    print(result)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
