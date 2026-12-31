"""Cross-fitted contextual preference model and non-executable runtime data."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss, average_precision_score
from sklearn.model_selection import GroupKFold

from wassermark.meaning_substitute import (
    _guard,
    _register,
    _key,
    _local,
    _evidence,
    _trees,
    FILE,
)
from .fit import ratings
from .context import read


def derive(data, g, frames):
    z = []
    for d, o, c, s in data:
        z.append(
            dict(
                prior=[o.edge.prior],
                trust=[o.edge.trust],
                local=_local(o, c, g),
                frame=_register(o, g, frames),
            )
        )
    return {k: np.asarray([row[k] for row in z], float) for k in z[0]}


def counts(data, y, idx):
    base = defaultdict(lambda: [0, 0])
    docs = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for i in idx:
        doc, o, ctx, s = data[i]
        key = _key(o)
        for k in (base[key], docs[doc][key]):
            k[0] += int(y[i])
            k[1] += 1
    return base, docs


def cross(data, y, idx):
    base, docs = counts(data, y, idx)
    values = []
    for d, o, c, s in data:
        k = _key(o)
        obs = {
            p: (base[p][0] - docs[d][p][0], base[p][1] - docs[d][p][1])
            for p in (k, k[::-1])
        }
        values.append(_evidence(o, obs))
    return np.asarray(values, float), {k: v for k, v in base.items() if v[1]}


def dump(model):
    trees = []
    for tree in model.estimators_[:, 0]:
        x = tree.tree_
        rows = []
        for i in range(x.node_count):
            left, right = int(x.children_left[i]), int(x.children_right[i])
            if left == right:
                rows.append([float(x.value[i, 0, 0]) * model.learning_rate])
            else:
                rows.append([int(x.feature[i]), float(x.threshold[i]), left, right])
        trees.append(rows)
    init = model.init_.class_prior_[1]
    return dict(bias=float(np.log(init / (1 - init))), trees=trees)


def fit(x, y, train, seed=15406):
    model = GradientBoostingClassifier(
        n_estimators=130,
        learning_rate=0.065,
        max_depth=3,
        min_samples_leaf=16,
        subsample=0.9,
        max_features=0.8,
        random_state=seed,
    ).fit(x[train], y[train])
    pred = model.predict_proba(x)[:, 1]
    serialized = dump(model)
    manual = np.array([_trees(z, serialized) for z in x])
    if not np.allclose(pred, manual, atol=0.00001):
        raise RuntimeError(
            f"Serialised predictions differ by {np.max(abs(pred - manual))}"
        )
    return serialized, pred


def report(name, y, prob, ix):
    y = y[ix]
    prob = prob[ix]
    top = y[np.argsort(-prob)]
    ranks = [float(np.mean(top[: max(1, int(len(top) * p))])) for p in (0.1, 0.25, 0.5)]
    at = []
    for cut in (0.7, 0.8, 0.85, 0.9, 0.925, 0.95):
        z = prob >= cut
        at.append([int(sum(z)), round(float(y[z].mean()), 4) if z.any() else None])
    print(
        name,
        "AUC AP LL",
        round(roc_auc_score(y, prob), 3),
        round(average_precision_score(y, prob), 3),
        round(log_loss(y, prob), 3),
        "by rank",
        np.round(ranks, 3),
        "by prob",
        at,
        flush=True,
    )


def validate(data, y, cols, groups, keep):
    ids = [d for d, o, c, s in data]
    pred = np.zeros(len(y))
    for ix, test in GroupKFold(n_splits=5).split(y, y, groups=ids):
        z, _ = cross(data, y, ix)
        x = np.column_stack([z if k == "evidence" else cols[k] for k in groups])
        model, p = fit(x, y, ix)
        pred[test] = p[test]
    report("+".join(groups), y, pred, keep)
    return pred


def train(data, y, cols, groups):
    idx = np.arange(len(y))
    z, obs = cross(data, y, idx)
    x = np.column_stack([z if k == "evidence" else cols[k] for k in groups])
    model, p = fit(x, y, idx)
    model["groups"] = groups
    model["counts"] = [[a, b, *v] for (a, b), v in sorted(obs.items())]
    return model


def main():
    from wassermark.meaning_graph import Graph

    cli = argparse.ArgumentParser()
    for arg in ("graph", "base", "asset", "new", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--skip-cv", action="store_true")
    opt = cli.parse_args()
    graph = Graph(opt.graph)
    data = list(read(opt.base)) + list(read(opt.new / "train.jsonl"))
    scores = ratings(Path(__file__).with_name("broad.tsv"))
    y = np.r_[
        ratings(Path(__file__).with_name("window.tsv")), (scores == 2).astype(int)
    ]
    assert len(y) == len(data)
    with gzip.open(opt.new / "profile.json.gz", "rt", encoding="utf-8") as f:
        frames = json.load(f)
    cols = derive(data, graph, frames)
    keep = np.array([_guard(o, graph) for d, o, c, s in data])
    print(len(y), sum(y), sum(keep), flush=True)
    full = ["prior", "trust", "local", "frame", "evidence"]
    if not opt.skip_cv:
        for missing in ("trust", "evidence", "frame", "none"):
            groups = [g for g in full if g != missing]
            validate(data, y, cols, groups, keep)
    model = train(data, y, cols, full)
    blind = train(data, y, cols, [g for g in full if g != "trust"])
    with gzip.open(opt.asset / FILE, "rt", encoding="utf-8") as f:
        bank = json.load(f)
    bank.update(fast=model, frames=frames, blind=blind)
    payload = gzip.compress(
        json.dumps(bank, ensure_ascii=False, separators=(",", ":")).encode(),
        compresslevel=5,
        mtime=0,
    )
    (opt.output / FILE).write_bytes(payload)
    print(len(payload), sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
