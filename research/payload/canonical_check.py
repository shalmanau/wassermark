"""Registered S1c deterministic checks before opening the two test sets."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import process_time_ns

import numpy as np

from wassermark import live_mark as app
from wassermark.payload import order_rank, rank_size
from wassermark.semantic import inversion_pvalue
from .canonical_controls import projections, rank_table, rank17, ranks, raw17, witness
from .canonical_data import Cached, save
from .canonical_pilot import retype


def verify():
    rng = np.random.default_rng(38225)
    book = rng.standard_normal((app.COUNT, 6, 384))
    lines = [f"Ёлка {i} and {chr(97+i)}." for i in range(12)]
    x = rng.standard_normal((len(lines), 384))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    encoder = Cached([app.canonical_item(t) for t in lines], x)
    channel = app.ListChannel(encoder, book, words_only=True)
    sent, original = channel.mark(lines, 6)
    visible = app.parse_lines(sent)
    changed = channel.detect(retype(visible))
    assert original == changed and original["number"] == 6 and original["exact"]
    duplicate = ["Ёлка 1", "ЕЛКА 999"] + lines[2:]
    assert not channel.detect(duplicate)["detected"]
    try:
        channel.mark(duplicate, 5)
    except app.MarkError:
        pass
    else:
        raise ArithmeticError("numeric duplicates were not rejected")
    report = {"retyping": True, "numeric_collision_abstention": True, "sizes": {}}
    for m in (9, 12):
        size = rank_size(m)
        h = size // (100 * app.COUNT)
        elapsed = []
        checks = 0
        for code in range(app.COUNT):
            y = rng.normal(size=(m, 384))
            y /= np.linalg.norm(y, axis=1, keepdims=True)
            optimum = app._assignment(y, book).orders[code]
            for order in (rng.permutation(m), optimum, np.roll(optimum, 1)):
                obj = y[order]
                table = rank_table(obj, book)
                actual = np.asarray([order_rank(c) for c in table])
                assert all(v is not None for v in actual)
                exact = ranks(table, prune=False)
                assert np.array_equal(exact, actual)
                tic = process_time_ns()
                quick = ranks(table)
                elapsed.append((process_time_ns() - tic)/1e6)
                assert np.array_equal(np.minimum(quick, h+1), np.minimum(actual, h+1))
                checks += len(actual)
                if np.array_equal(order, optimum):
                    assert exact[code] == 1
                    outcome = rank17(obj, book)
                    assert outcome.code == code and not outcome.ambiguous
            vals = projections(y, book)
            order = np.argsort(vals[code])
            for seq in (order, rng.permutation(m), order[::-1]):
                counts = [sum(v[seq[a]] > v[seq[b]] for a in range(m) for b in range(a+1, m))
                          for v in vals]
                p = min(1.0, app.COUNT * inversion_pvalue(m, min(counts)))
                decision = raw17(y[seq], book)
                assert (p <= .01) == decision.accepted(.01)
                if p <= .01:
                    assert abs(decision.p - p) < 1e-12
                    assert decision.ambiguous == (counts.count(min(counts)) > 1)
                    assert decision.code == counts.index(min(counts))
        # All tied costs have conservative upper-tail count equal to group size.
        assert ranks(np.zeros((1, m, m)))[0] == size
        report["sizes"][m] = dict(group=size, bound=h, witness=witness(m).shape[1],
                                  checks=checks, median_ms=float(np.median(elapsed)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    target = parser.parse_args().output
    results = verify()
    save(target, results)
    print(results, flush=True)
