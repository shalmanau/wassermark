"""Distillation by conditioning on observed decisions and integrating the last race."""
from __future__ import annotations

from collections import defaultdict
import argparse
from pathlib import Path
from time import process_time

import numpy as np

from research.clock_distill.reader import EDGES, MASS, Features, Profile
from research.pivot_choice.features import tokenizer
from research.prose_race.availability import categorical, documents, verify


def interval_mass(age, rate):
    """Distribution of exp[-age-rate*Exp(1)] in consecutive dyadic bins."""
    b = -np.log(EDGES)
    cdf = np.exp(-np.maximum(b[None, :] - age[:, None], 0.) / rate[:, None])
    return np.diff(cdf, axis=1, prepend=0., append=1.)


class Teacher:
    def __init__(self, doc, prob, features):
        self.features = features
        self.doc = doc
        self.prob = prob
        self.order = np.argsort(doc.steps, kind="stable")
        self.rates = []
        self.id_to_code = features.classes.code
        for probs, ids in zip(prob, doc.ids, strict=True):
            mass = defaultdict(float)
            for p, token in zip(probs, ids, strict=True):
                if p > 0 and (code := self.id_to_code(int(token))):
                    mass[code] += p
            total = sum(mass.values())
            self.rates.append({k: p / total for k, p in mass.items()})

    def targets(self, ids, times):
        text = self.features.tok.decode(ids.tolist(), skip_special_tokens=False)
        rows = self.features(text)
        if not rows:
            return [], np.empty((0, len(MASS)))
        # Retain exactly the ages and rates needed for visible addresses.
        needed = {c for c, _, _ in rows}
        age = {c: 0. for c in needed}
        previous = defaultdict(list)
        for t in self.order:
            win = self.id_to_code(int(ids[t]))
            if not win:
                continue
            rates = self.rates[t]
            for c in needed:
                if c == win:
                    previous[c].append((age[c], rates[c]))
                    age[c] = 0.
                elif c in rates:
                    age[c] += rates[c] * times[t]
        # An overcount at the reader may expose the very next interval W.
        for c in needed:
            previous[c].append((age[c], 1.))
        ends = [previous[c][k] if k < len(previous[c]) else (0., 1.) for c, k, _ in rows]
        age, rate = np.asarray(ends).T
        return rows, interval_mass(age, rate)


def train(features, trace):
    verify(trace)
    hist = defaultdict(lambda: np.zeros(len(MASS)))
    started = process_time()
    for family, name in enumerate(("ar", "fast")):
        for index, doc in enumerate(documents(trace, name)[:16]):
            teacher = [Teacher(doc, doc.distribution(temp, 64), features) for temp in (.9, .5)]
            for j in range(128):
                rng = np.random.default_rng([73717, family, index, j])
                model = teacher[j % 2]
                n = len(doc.ids)
                pick = categorical(model.prob, rng.random((1, n)))[0]
                ids = doc.ids[np.arange(n), pick]
                rows, weights = model.targets(ids, rng.exponential(size=n))
                if (weights < 0.).any() or not np.allclose(weights.sum(axis=1), 1.):
                    raise ArithmeticError("invalid label distribution")
                for (_, _, group), probability in zip(rows, weights, strict=True):
                    for stop in (0, 1, 2, 4):
                        hist[group[:stop]] += probability
        print(name, round(hist[()].sum()), process_time() - started, flush=True)
    return Profile(dict(hist))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "trace", "opus", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    features = Features(tokenizer(args.tokenizer), args.opus)
    profile = train(features, args.trace)
    profile.dump(args.output)


if __name__ == "__main__":
    main()
