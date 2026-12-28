"""Measure the part of paired-score agreement that survives lexical cancellation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from research.diffusion.align import (
    SEEDS, canonical, corr, dense_ids, digest, markllm_unigram, matrix, source_lexicon, sum_scores,
)

ASSET = "c1a7c5589867ccdb9a3b2af55c9a4c1d732f795a32496db3afc2a1f2eec0ab0b"
PAWS = "e91c4c89a3d74deaf82bf2e87e626cf8d69d85f3c8e736b1ab3b6c3503ff26da"


def datasets(asset, paws):
    if digest(asset) != ASSET or digest(paws) != PAWS:
        raise ValueError("Check dataset revision")
    originals = pq.read_table(asset, use_threads=False).slice(1680, 320).to_pylist()
    yield "asset", [(i, r["original"], s) for i, r in enumerate(originals) for s in r["simplifications"]]
    groups, seen = {0: [], 1: []}, set()
    for r in pq.read_table(paws, use_threads=False).to_pylist():
        x, y = r["sentence1"], r["sentence2"]
        a, b = canonical(x), canonical(y)
        if a in seen or b in seen:
            continue
        seen.update((a, b))
        groups[int(r["label"])].append((r["id"], x, y))
    for label, rows in groups.items():
        yield f"paws_{label}", rows


def summary(ids, fields):
    labels = list(fields)
    data = np.asarray(list(fields.values()))
    x, y = data[:, 0], data[:, 1]
    result = {"n_pairs": len(ids), "n_sources": len(set(ids))}
    if len(set(ids)) < 100:
        result["insufficient"] = True
        return result
    groups, indexes = np.unique(ids, return_inverse=True)
    by_group = [np.flatnonzero(indexes == g) for g in range(len(groups))]
    random = np.random.default_rng(5155)
    point = corr(x, y)
    boot = np.empty((500, len(labels)))
    for i in range(len(boot)):
        indices = np.concatenate([by_group[j] for j in random.integers(len(groups), size=len(groups))])
        boot[i] = corr(x[..., indices], y[..., indices]).mean(axis=1)
    for j, name in enumerate(labels):
        result[name] = dict(seed_r=point[j].tolist(), mean_r=float(point[j].mean()),
                            ci95=np.quantile(boot[:, j], [0.025, 0.975]).tolist())
    a, b = labels.index("h2"), labels.index("random_lexical")
    result["gain"] = dict(mean=float((point[a]-point[b]).mean()),
                          ci95=np.quantile(boot[:, a]-boot[:, b], [0.025, 0.975]).tolist())
    return result


def compare(rows, tok, tables):
    ids, src, tgt = zip(*rows)
    left, right = dense_ids(src, tok), dense_ids(tgt, tok)
    lex = source_lexicon(tok)
    vocab = {w: i for i, w in enumerate(tables["en"])}

    def lexical(side):
        return [[lex[t] for t in s if lex[t] is not None] for s in side]

    def project(s1, s2):
        a, _, _ = matrix(s1, vocab)
        b, _, _ = matrix(s2, vocab)
        results = {}
        for tag, method in [("a0", "random_lexical"), ("a1", "h2")]:
            weights = np.stack([tables[f"{tag}_{k}"] for k in SEEDS]).T
            results[method] = ((a @ weights).T, (b @ weights).T)
        return results

    x, y = lexical(left), lexical(right)
    all_scores = project(x, y)
    masks = [markllm_unigram(tok.get_vocab_size(), key) for key in SEEDS]
    all_scores["unigram"] = tuple(np.stack([sum_scores(side, m) for m in masks]) for side in (left, right))
    kept, rem_x, rem_y, matches = [], [], [], []
    for i, seq_a, seq_b in zip(ids, x, y, strict=True):
        a, b = Counter(seq_a), Counter(seq_b)
        intersection = a & b
        matches.append(2 * intersection.total() / max(1, a.total()+b.total()))
        ax, by = list((a-b).elements()), list((b-a).elements())
        if any(t in vocab for t in ax) and any(t in vocab for t in by):
            kept.append(i)
            rem_x.append(ax)
            rem_y.append(by)
    return dict(mean_dice=float(np.mean(matches)), identical_feature_bags=int(np.sum(np.array(matches) == 1)),
                full=summary(ids, all_scores), residual=summary(kept, project(rem_x, rem_y)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("asset", "paws", "tables", "tokenizer", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    out = dict(keys=SEEDS, table_sha=digest(args.tables), tokenizer_sha=digest(args.tokenizer))
    with np.load(args.tables, allow_pickle=False) as f:
        tables = dict(f)
    for label, rows in datasets(args.asset, args.paws):
        out[label] = compare(rows, tok, tables)
    text = json.dumps(out, indent=2, allow_nan=False)
    args.out.write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
