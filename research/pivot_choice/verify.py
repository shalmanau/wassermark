"""Independent arithmetic, prefix and level checks for B3."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from research.pivot_choice.features import observed, tokenizer
from research.pivot_choice.scores import (
    BASELINES, MASS, METHODS, READERS, Pivotal, controls, li_reference, midpoint, null_law, scores,
)
from wassermark.projected_race import ProjectedRace, next_codes

TEXT = (
    "Проверь, пожалуйста, как в этом тексте раскрываются слова с буквой Ё и ДЕФИСОМ.",
    "Sunlight is not merely white. It's a mixture of colours!",
    "Россия 2026 года, 1960-е: счёт, ЛЁД и cloud-based проверка 😊.",
)


def check_tokens(tok):
    race = ProjectedRace(tok, bytes(32))
    for text in TEXT:
        raw = tok.encode(text, add_special_tokens=False).ids
        ids = race.ids(text)
        direct = {}
        for j, t in enumerate(raw):
            index, codes = next_codes(race, raw[:j], [t])
            if codes[0] is not None:
                direct.setdefault(index, codes[0])
        expected = [direct.get(i) == t for i, t in enumerate(ids)]
        if (ids, expected) != observed(tok, text):
            raise AssertionError("mismatch with incremental canonicalization")


def check_polynomial(rng):
    errors = []
    for n in range(1, 6):
        table = scores(rng.random(n), rng.random(n), "full")
        law = null_law(table)
        counts = [0]*len(law)
        for slots in product(range(len(MASS)), repeat=n):
            index = sum(table[j, s] for j, s in enumerate(slots))
            weight = 1
            for s in slots:
                weight *= int(256*MASS[s])
            counts[index] += weight
        if sum(counts) != 256**n:
            raise ArithmeticError("lost integer mass")
        oracle = np.array(counts, dtype=float)/256**n
        err = np.max(np.abs(law-oracle))
        if err > 1e-14:
            raise AssertionError(err)
        detector = Pivotal.from_table(table)
        if not (detector.tail >= oracle[::-1].cumsum()[::-1]).all():
            raise AssertionError("tail underestimated")
        errors.append(float(err))
    return max(errors)


def null_simulation(rng, n=65, trials=65536):
    r = np.linspace(.05, 1, n)
    q = np.tile([0., .0125, .15, .95, .5], n//5)
    models = {k: Pivotal.from_table(scores(r, q, k)) for k in READERS}
    ref = li_reference([n])
    levels = (.01, .001)
    counts = {k: np.zeros(2, dtype=int) for k in METHODS}
    for _ in range(trials//256):
        x = midpoint(rng, (256, n))
        u = np.stack((1-x, x), axis=1)
        res = {k: s.pvalues(u) for k, s in models.items()}
        res.update(controls(u, ref))
        if set(res) != set(METHODS):
            raise AssertionError("omitted reader")
        for name, p in res.items():
            first = p[0]
            reverse = 1-u[0]
            if name in READERS:
                opposite = models[name].pvalues(reverse)
            else:
                opposite = controls(reverse, ref)[name]
            if not np.allclose(first, opposite[::-1], atol=1e-13, rtol=0):
                raise AssertionError("bit asymmetry")
            counts[name] += ((2*p.min(axis=1))[:, None] <= np.array(levels)).sum(axis=0)
    # The Li calibration is shared across documents. Its Monte Carlo noise matters.
    for name in METHODS:
        for i, alpha in enumerate(levels):
            var = alpha*(1-alpha)/trials
            if name in ("li10", "li30"):
                var += 2*alpha*(1-alpha/2)/20000
            if counts[name][i] / trials > alpha + 5*np.sqrt(var):
                raise AssertionError((name, counts[name]))
    return {"trials": trials, "length": n, "alpha": levels,
            "false_positives": {k: v.tolist() for k, v in counts.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check_tokens(tokenizer(args.tokenizer))
    record = dict(prefix_tests=len(TEXT), max_polynomial_error=check_polynomial(np.random.default_rng(70135)),
                  null=null_simulation(np.random.default_rng(70133)))
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    print(record)


if __name__ == "__main__":
    main()
