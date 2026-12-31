"""Estimate edit-family costs using the two disclosed review panels only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

from research.meaning_fluency.measure import auc, records
from wassermark.meaning_pressure import Discourse

SERIES = {
    "S171": ("auditFinal", "holdout.jsonl", "panels"),
    "S181": ("checkFinal", "holdoutSecond.jsonl", "roundTwo"),
}
METHODS = ("original", "discourse", "family", "combined")
LOSS = (0, 1, 4)


@dataclass(frozen=True)
class Sample:
    kind: str
    issue: int
    original: float
    discourse: float


@dataclass(frozen=True)
class Article:
    series: str
    edits: tuple[Sample, ...]


def load(root):
    articles = []
    ids, bodies = set(), set()
    for series, names in SERIES.items():
        for did, text, bank, labels in records(*(root / name for name in names)):
            if did in ids or text in bodies:
                raise ValueError("Repeated article in review panels")
            ids.add(did)
            bodies.add(text)
            style = Discourse(text)
            rows = tuple(
                Sample(e.kind, label, e.cost, style.price((e,)))
                for e, label in zip(bank, labels, strict=True)
            )
            articles.append(Article(series, rows))
    return articles


def family(kind):
    if kind.startswith(("dense-noun-", "dense-verb-")):
        return "-".join(kind.split("-", 2)[:2])
    if kind.startswith("flex-group-"):
        return kind.rstrip("0123456789")
    return kind


def fit(train):
    """The empty key holds the global mean. Other keys name rules and their parents."""
    counts, losses = Counter(), Counter()
    for doc in train:
        for row in doc.edits:
            key = family(row.kind)
            for name in {"", key.partition("-")[0], key}:
                counts[name] += 1
                losses[name] += LOSS[row.issue]
    costs = {"": 10 * losses[""] / counts[""]}
    for key in sorted(counts):
        if not key:
            continue
        parent, sep, _ = key.partition("-")
        weight, base = (8, parent) if sep else (24, "")
        costs[key] = (10 * losses[key] + weight * costs[base]) / (counts[key] + weight)
    return {key: round(cost, 4) for key, cost in costs.items()}


def predict(doc, costs):
    scored = []
    for row in doc.edits:
        key = family(row.kind)
        prior = costs.get(key, costs.get(key.partition("-")[0], costs[""]))
        combined = round(row.discourse + prior, 4)
        scored.append((row.issue, row.original, row.discourse, prior, combined))
    return scored


def leave_one_out(docs):
    return [predict(doc, fit(docs[:i] + docs[i + 1 :])) for i, doc in enumerate(docs)]


def _pairs(rows, index, level):
    pos = [r[index] for r in rows if r[0] >= level]
    neg = [r[index] for r in rows if r[0] < level]
    count = len(pos) * len(neg)
    return (auc(pos, neg) or 0) * count, count


def _top(rows, index, level):
    highest = max(r[index] for r in rows)
    return mean(r[0] >= level for r in rows if r[index] == highest)


def _ratio(wins, count):
    return round(wins / count, 6) if count else None


def _difference(docs):
    """Cluster bootstrap for the difference on fixed out-of-fold predictions."""
    pairs = []
    for rows in docs:
        prev, count = _pairs(rows, 2, 1)
        new, _ = _pairs(rows, 4, 1)
        pairs.append((new - prev, count))
    rng = Random(185)
    delta = []
    for _ in range(2000):
        sampled = rng.choices(pairs, k=len(pairs))
        wins, totals = zip(*sampled)
        if sum(totals):
            delta.append(sum(wins) / sum(totals))
    delta.sort()
    return [round(delta[int(p * len(delta))], 6) for p in (0.025, 0.975)] if delta else None


def grade(docs):
    all_rows = [r for rows in docs for r in rows]
    labels = Counter(r[0] for r in all_rows)
    out = dict(articles=len(docs), edits=len(all_rows), labels=[labels[k] for k in range(3)])
    for level, flag in enumerate(("any", "major"), 1):
        block = {}
        for i, method in enumerate(METHODS, 1):
            wins, totals = zip(*(_pairs(rows, i, level) for rows in docs))
            block[method] = dict(
                within=_ratio(sum(wins), sum(totals)),
                pooled=_ratio(*_pairs(all_rows, i, level)),
                top_one=round(mean(_top(rows, i, level) for rows in docs), 6),
            )
        block["within_pairs"] = sum(totals)
        block["comparable_articles"] = sum(t > 0 for t in totals)
        out[flag] = block
    out["delta_any_95"] = _difference(docs)
    return out


def evaluate(docs):
    scores = leave_one_out(docs)
    output = {"LOAO": grade(scores)}
    for series in SERIES:
        own = [pred for doc, pred in zip(docs, scores, strict=True) if doc.series == series]
        output["LOAO_on_" + series] = grade(own)
        costs = fit([d for d in docs if d.series != series])
        output["transfer_to_" + series] = grade(
            [predict(d, costs) for d in docs if d.series == series]
        )
    primary = output["LOAO"]["any"]
    save = primary["combined"]["within"] > 0.68
    recommend = save and primary["combined"]["within"] > primary["discourse"]["within"]
    output.update(save=save, recommend=recommend)
    if save:
        output["costs"] = fit(docs)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(load(args.root)), indent=2, ensure_ascii=False))
