"""Cross-fitted check of context vectors and lexical agreement for S154-L."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

from research.inline_s70.resources import checked, index, normalize
from research.meaning_substitute.calibrate import cross, derive, fit
from research.meaning_substitute.context import read
from research.meaning_substitute.fit import ratings
from wassermark.meaning_graph import Graph
from wassermark.meaning_substitute import _guard, _key, _load


def lexical(data, resources, graph):
    from navec import Navec

    senses, _, freq = index(resources)
    vectors = Navec.load(
        checked(resources, "lib/natasha/data/emb/navec_news_v1_1B_250K_300d_100q.tar")
    )

    @lru_cache(maxsize=24000)
    def vector(expr):
        values = []
        for word in expr.split():
            if not word.isalpha():
                continue
            key = word if word in vectors else normalize(graph.parse(word)[0].normal_form)
            if key in vectors:
                values.append(vectors[key])
        if not values:
            return None
        val = np.mean(values, axis=0)
        return val / max(1e-8, np.linalg.norm(val))

    def relate(u, v):
        if u is None or v is None:
            return 0.0
        return float(u @ v)

    lexical = []
    contextual = []
    for _, op, _, _ in data:
        a, b = _key(op)
        left, right = senses.get(a, set()), senses.get(b, set())
        sources = {s for s, _ in left & right}
        f, g = (min(freq.get(word, 0) for word in expr.split()) for expr in (a, b))
        x, y = vector(a), vector(b)
        lexical.append(
            [
                len(sources),
                len(left),
                len(right),
                len(left & right),
                len(left ^ right),
                len(left & right) / max(1, len(left | right)),
                f,
                g,
                g - f,
                abs(g - f),
                relate(x, y),
                relate(vector(normalize(op.old)), vector(normalize(op.new))),
            ]
        )
        context = []
        for side in [op.left[::-1], op.right, op.left + op.right]:
            v = [vector(w) for w in side if len(w) > 2 and w.isalpha()]
            v = [z for z in v if z is not None]
            s = [relate(x, z) for z in v]
            t = [relate(y, z) for z in v]
            delta = [j - i for i, j in zip(s, t, strict=True)]
            context.extend([len(v), relate(x, v[0]) if v else 0.0, relate(y, v[0]) if v else 0.0])
            for seq in [s, t, delta]:
                context.extend(
                    [min(seq, default=0.0), max(seq, default=0.0), sum(seq) / max(1, len(seq))]
                )
        contextual.append(context)
    return dict(lexical=np.asarray(lexical, float), contextual=np.asarray(contextual, float))


def summarize(name, y, p, mask):
    if not mask.any():
        return
    print(
        name,
        len(p[mask]),
        "AUC/AP/logloss",
        *[
            round(float(f(y[mask], p[mask])), 4)
            for f in [roc_auc_score, average_precision_score, log_loss]
        ],
    )
    for floor in (0.7, 0.8, 0.85, 0.9, 0.95):
        chosen = (p >= floor) & mask
        print(
            floor,
            int(chosen.sum()),
            int(y[chosen].sum()),
            round(float(y[chosen].mean()), 4) if chosen.any() else "-",
        )
    print(flush=True)


def run(assets, resources, models):
    g = Graph(models / "graph.json")
    bank = _load(models)
    data = list(read(assets / "v1" / "train.jsonl")) + list(read(assets / "v3" / "train.jsonl"))
    notes = Path(__file__).parent.parent / "meaning_substitute"
    y = np.r_[ratings(notes / "window.tsv"), (ratings(notes / "broad.tsv") == 2).astype(int)]
    if not len(data) == len(y) == 4800:
        raise ValueError("Unexpected S154-L samples")
    keep = np.array([_guard(o, g) for d, o, c, s in data], bool)
    cols = derive(data, g, bank.frames)
    cols.update(lexical(data, resources, g))
    groups = [d for d, o, c, s in data]
    baseline = None
    for extra in [[], ["lexical"], ["lexical", "contextual"]]:
        name = "+".join(["v3"] + extra)
        pred = np.zeros(len(y))
        for train, test in GroupKFold(n_splits=5).split(y, y, groups=groups):
            scores, _ = cross(data, y, train)
            features = np.column_stack(
                [cols[k] for k in ("prior", "trust", "local", "frame")]
                + [scores]
                + [cols[k] for k in extra]
            )
            _, p = fit(features, y, train)
            pred[test] = p[test]
        summarize(name, y, pred, keep)
        if baseline is None:
            baseline = pred
        else:
            summarize(name + " residual", y, pred, keep & (baseline < 0.70))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("assets", "resources", "models"):
        cli.add_argument(arg, type=Path)
    opt = cli.parse_args()
    run(opt.assets, opt.resources, opt.models)
