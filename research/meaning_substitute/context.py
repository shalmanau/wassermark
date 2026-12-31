"""Cross-fit the acceptability prior by source document. Export data only."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from wassermark.meaning_substitute import (
    _conditional,
    _Option,
    _Edge,
    _key,
    _evidence,
    _local,
    _prior,
    _posterior,
    FILE,
)
from .fit import ratings


def read(path):
    for line in path.read_text().splitlines():
        obj = json.loads(line)
        o = obj["op"]
        o["edge"]["old"] = tuple(o["edge"]["old"])
        o["edge"] = _Edge(**o["edge"])
        o["left"] = tuple(o["left"])
        o["right"] = tuple(o["right"])
        yield obj["id"], _Option(**o), obj["context"], obj["scores"]


def counts(data, labels, idx, exclude=()):
    stats = defaultdict(lambda: [0, 0])
    for i in idx:
        doc, o, ctx, s = data[i]
        if doc in exclude:
            continue
        cur = stats[_key(o)]
        cur[0] += int(labels[i])
        cur[1] += 1
    return stats


def features(data, graph):
    z = []
    for d, o, c, s in data:
        prior, trust = _prior(o)
        z.append(
            dict(
                prior=[prior],
                trust=[trust],
                local=_local(o, c, graph),
                t5=_conditional(s) if s else [],
            )
        )
    return {k: np.array([rec[k] for rec in z], float) for k in z[0]}


def table(data, labels, cols, train, groups):
    idx = sorted({data[i][0] for i in train})
    obs = counts(data, labels, train)
    per_doc = {k: counts(data, labels, train, {k}) for k in idx}
    stats = np.asarray(
        [_evidence(o, per_doc.get(d, obs)) for d, o, c, s in data], float
    )
    z = [(stats if g == "evidence" else cols[g]) for g in groups]
    return np.column_stack(z), obs


def fit(x, y, train, reg=0.16):
    scale = StandardScaler().fit(x[train])
    model = LogisticRegression(C=reg, max_iter=400).fit(
        scale.transform(x[train]), y[train]
    )
    w = model.coef_[0] / scale.scale_
    b = model.intercept_[0] - w @ scale.mean_
    pred = model.predict_proba(scale.transform(x))[:, 1]
    out = dict(coef=w.tolist(), bias=float(b))
    assert np.max(np.abs(pred - np.asarray([_posterior(row, out) for row in x]))) < 1e-8
    return out, pred


def report(name, y, pred):
    n = len(y)
    top = y[np.argsort(-pred)]
    scores = [f"{sum(top[:k]) / k:.3f}" for k in (n // 10, n // 4, n // 2, n // 3 * 2)]
    cover = []
    for threshold in (0.8, 0.85, 0.9, 0.95):
        z = pred >= threshold
        cover.append(f"{sum(z)}@{y[z].mean():.3f}" if z.any() else "-")
    print(
        name,
        "AUC AP LL",
        round(roc_auc_score(y, pred), 3),
        round(average_precision_score(y, pred), 3),
        round(log_loss(y, pred), 3),
        "by rank",
        *scores,
        "by prob",
        *cover,
        flush=True,
    )


def validate(data, y, cols, groups, reg):
    ids = [d for d, o, c, s in data]
    pred = np.zeros(len(y))
    for ix, test in GroupKFold(n_splits=5).split(y, y, groups=ids):
        x, _ = table(data, y, cols, ix, groups)
        model, p = fit(x, y, ix, reg)
        pred[test] = p[test]
    report("+".join(groups), y, pred)
    return pred


def train(data, y, cols, groups, reg):
    idx = np.arange(len(y))
    x, obs = table(data, y, cols, idx, groups)
    model, p = fit(x, y, idx, reg)
    model["groups"] = groups
    model["counts"] = [[a, b, *v] for (a, b), v in sorted(obs.items())]
    return model


def main():
    from wassermark.meaning_graph import Graph

    cli = argparse.ArgumentParser()
    for name in ("graph", "training", "asset", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--reg", type=float, default=0.16)
    cli.add_argument("--fast-only", action="store_true")
    opt = cli.parse_args()
    data = list(read(opt.training))
    y = ratings(Path(__file__).with_name("window.tsv"))
    assert len(y) == len(data)
    cols = features(data, Graph(opt.graph))
    print(len(y), sum(y), cols.keys(), flush=True)
    full = ["prior", "trust", "local", "evidence", "t5"]
    ablations = (
        ["prior", "local"],
        ["prior", "local", "t5"],
        ["prior", "trust", "local", "t5"],
        ["prior", "trust", "local", "evidence"],
        ["prior", "local", "evidence", "t5"],
        full,
    )
    model = None
    if not opt.fast_only:
        if not cols["t5"].shape[1]:
            raise ValueError(
                "Fast sample file supplied. Use --fast-only or rescore using ruT5."
            )
        for groups in ablations:
            validate(data, y, cols, groups, opt.reg)
        model = train(data, y, cols, full, opt.reg)
    fast = train(data, y, cols, full[:-1], opt.reg)
    with gzip.open(opt.asset / FILE, "rt", encoding="utf-8") as f:
        bank = json.load(f)
    bank.update(accept=model, fast=fast)
    payload = gzip.compress(
        json.dumps(bank, ensure_ascii=False, separators=(",", ":")).encode(),
        compresslevel=5,
        mtime=0,
    )
    (opt.output / FILE).write_bytes(payload)
    print(len(payload), sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
