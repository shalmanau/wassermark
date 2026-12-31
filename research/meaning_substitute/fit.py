"""Fit an edge-level ridge prior and shrink supervised lexical evidence to it."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from .material import edges, digest
from .expand import additional

EXPECTED = "96a2c060c9c0319f29d6a796e1167cc2dd8c9a1319e717ac780637dd12c0857c"


def ratings(path):
    ans = []
    for line in path.read_text().splitlines():
        start, labels = line.split()
        assert len(ans) == int(start)
        ans.extend(map(int, labels))
    return np.array(ans)


def fit(graph, spans, profile, labels, navec):
    rows = edges(graph, spans)
    assert digest(rows) == EXPECTED
    if len(labels) > len(rows):
        extra = additional(graph, spans, profile, rows)
        assert (
            digest(extra)
            == "3079b0f10f6dd3d567b0e01dba9c294b33a9732ada299c02bd15a8ab8a852c79"
        )
        rows.extend(extra)
    assert len(rows) == len(labels)
    vocab, unigrams, bigrams = profile
    index = {t: i for i, t in enumerate(vocab)}
    lex = {(e["a"], e["b"]): e for e in graph}
    seq = {
        (a, b): dict(x=x, y=y, high=h, q=q, n=x + y, shared=0, syn=0, forms=1)
        for a, b, x, y, h, q in spans
    }
    marginal = Counter()
    for r in graph:
        for i in ("a", "b"):
            marginal[r[i]] += r["n"]
    for a, b, x, y, h, q in spans:
        if " " in a or " " in b or not marginal[a] or not marginal[b]:
            marginal[a] += x + y
            marginal[b] += x + y

    def frequency(t):
        idx = [index.get(w, 0) for w in t.split()]
        if len(idx) == 1:
            return unigrams[idx[0]]
        return min(bigrams[i].get(str(j), 0) for i, j in zip(idx, idx[1:]))

    def features(row):
        mode, a, b = row
        m = lex[a, b] if mode == "L" else seq[a, b]
        n = m["n"]
        ua, ub = frequency(a), frequency(b)
        x, y = m["x"], m["y"]
        sim = float(navec.sim(a, b)) if (a in navec and b in navec) else 0
        return [
            mode == "L",
            math.log1p(n),
            m["high"] / n,
            m["q"],
            min(x, y) / n,
            math.log1p(min(x, y)),
            m["shared"],
            m["syn"],
            math.log1p(m["forms"]),
            min(x, y),
            math.log1p(min(ua, ub)),
            math.log1p(max(ua, ub)),
            n / math.sqrt(marginal[a] * marginal[b]),
            sim,
            bool(sim),
            np.log((max(ua, ub) + 1) / (min(ua, ub) + 1)),
            abs(len(a) - len(b)),
            min(len(a), len(b)),
            min(len(a.split()), len(b.split())),
            max(len(a.split()), len(b.split())),
        ]

    x = np.array([features(row) for row in rows], dtype=float)
    x = (x - x.mean(0)) / (np.std(x, 0) + 1e-8)
    x = np.column_stack([np.ones(len(rows)), x])
    # Exact leave-one-example-out ridge predictions: no edge IDs or labels as features.
    reg = np.eye(x.shape[1]) * 10
    reg[0, 0] = 0
    z = x @ np.linalg.inv(x.T @ x + reg)
    hat = np.sum(z * x, 1)
    pred = (z @ (x.T @ labels) - hat * labels) / (1 - hat)
    print("edge LOOCV", np.corrcoef(pred, labels)[0, 1], np.mean(np.abs(pred - labels)))
    out = []
    for row, y, m in zip(rows, labels, pred):
        mode, a, b = row
        meta = lex[a, b] if mode == "L" else seq[a, b]
        # Prior for cheap selection is independent of every test article.
        p = 0.82 * y + 0.18 * m
        out.append([mode, a, b, round(p, 4), round(m, 4), meta["n"], meta["q"]])
    return out


def main():
    from navec import Navec

    cli = argparse.ArgumentParser()
    for name in ["graph", "spans", "profile", "navec", "output"]:
        cli.add_argument(name, type=Path)
    opt = cli.parse_args()
    with gzip.open(opt.profile, "rt") as f:
        profile = json.load(f)
    labels = np.concatenate(
        [
            ratings(Path(__file__).with_name(name))
            for name in ("ratings.tsv", "extra.tsv")
        ]
    )
    prior = fit(
        json.loads(opt.graph.read_bytes()),
        json.loads(opt.spans.read_bytes()),
        profile,
        labels,
        Navec.load(str(opt.navec)),
    )
    data = gzip.compress(
        json.dumps(
            dict(version=1, prior=prior, profile=profile),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode(),
        compresslevel=5,
        mtime=0,
    )
    opt.output.write_bytes(data)
    print(len(data), sha256(data).hexdigest())


if __name__ == "__main__":
    main()
