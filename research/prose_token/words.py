"""P2e. Read only normalised letters in the released H2b continuations."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom
from tokenizers import Tokenizer

from research.diffusion.align import SEEDS, dense_ids, markllm_unigram, source_lexicon
from research.prose_token.replay import METHODS, load
from wassermark.evaluation import empirical_threshold, paired_delta
from wassermark.wordcode import lexical_text


def summary(seq, table):
    values = np.asarray([table[t] for t in seq])
    return np.zeros(3) if not len(values) else values.sum(0)/np.sqrt(len(values))


def measures(base, canonical, with_space, table, unigram):
    a, b = sorted(set(canonical)), sorted(set(with_space))
    union = sorted(set(a+b))
    primary = a if unigram else union
    counters = Counter(canonical)
    root = (np.zeros(3) if not counters else
            sum(table[t]*np.sqrt(n) for t, n in counters.items())/np.sqrt(len(canonical)))
    values = dict(native=summary(sorted(set(base)), table), primary=summary(primary, table),
                  leading=summary(b, table), root=root)
    if unigram:
        values.update(union=summary(union, table), size=len(a),
                      hits=(table[a] > 0).sum(axis=0))
    return values


def group(items, n):
    if len(items) % n:
        raise ValueError("Block does not divide sample")
    return [" ".join(items[i:i+n]) for i in range(0, len(items), n)]


def assess(series, method, table, blocks, sources):
    scores = {}
    raw = {}
    for part, values in series.items():
        field = {name: np.stack([r[name] for r in values]) for name in values[0]}
        if method == 'unigram':
            u, hits = field.pop("size"), field.pop("hits")
            raw[part] = u
            p = hypergeom.sf(hits-1, len(table), len(table)//2, u[:, None])
            if not np.isfinite(p).all():
                raise ValueError("Invalid tail")
            field["hypergeom"] = 1.-p
        scores[part] = field
    out = {}
    paired = {}
    for name in scores["calibration"]:
        record = {}
        for alpha in ((.01, .001) if blocks == 1 or name == "hypergeom" else (.01,)):
            tp, fp = [], []
            for j, seed in enumerate(SEEDS):
                if name == 'hypergeom':
                    threshold = 1.-alpha
                    test = lambda data: data >= threshold
                else:
                    threshold = empirical_threshold(scores["calibration"][name][:, j], alpha)
                    test = lambda data: data > threshold
                pos = scores[(method, seed)][name][:, j]
                tp.append(test(pos))
                fp.append(test(scores["negative"][name][:, j]))
            if alpha == .01:
                paired[name] = np.mean(tp, axis=0)
            record[str(alpha)] = dict(tpr=float(np.mean(tp)), fpr=float(np.mean(fp)),
                                      tp=np.sum(tp, axis=1).tolist(), fp=np.sum(fp, axis=1).tolist())
        out[name] = record
    if method == "unigram":
        pooled = np.concatenate([raw[method, seed] for seed in SEEDS])
        out['types'] = dict(empty=int(np.sum(pooled == 0)), mean=float(pooled.mean()),
                            q10_50_90=np.quantile(pooled, [.1, .5, .9]).tolist())
    out["primary_minus_native"] = paired_delta(paired['primary'], paired['native'],
                                               sources, seed=815, draws=3000)
    return out


def evaluate(rows, index, weights, tok, length):
    blocks = max(1, length//32)
    texts = tok.decode_batch([row["ids"][:min(32, length)] for row in rows])
    grouped, sizes = [], {}
    for part, ii in index.items():
        values = group([texts[i] for i in ii], blocks)
        sizes[part] = slice(len(grouped), len(grouped)+len(values))
        grouped.extend(values)
    names = [str(rows[i]["source"]) for i in index["clean"]]
    sources = group(names, blocks)
    flat = [lexical_text(x) for x in grouped]
    base = dense_ids(grouped, tok)
    canonical = dense_ids(flat, tok)
    leading = dense_ids([" "+t if t else "" for t in flat], tok)
    report = dict(blocks=blocks, n_pos=288//blocks, n_neg=1152//blocks,
                  empty=sum(not s for s in flat), n_total=len(flat))
    for method in METHODS:
        table, lex = weights[method]
        def terms(seq):
            return seq if lex is None else [lex[i] for i in seq if lex[i] is not None]
        stats = [measures(terms(a), terms(b), terms(c), table, lex is None)
                 for a, b, c in zip(base, canonical, leading, strict=True)]
        series = {name: stats[sl] for name, sl in sizes.items()}
        out = assess(series, method, table, blocks, sources)
        raw, new = out['native']['0.01'], out['primary']['0.01']
        if length == 32:
            out["passed"] = bool(new['tpr'] >= .8*raw['tpr'] and new['fpr'] <= .015)
        print(length, method, raw["tpr"], new["tpr"], new["fpr"], flush=True)
        report[method] = out
    return report


def run(args):
    rows, index, data, meta = load(args)
    tok = Tokenizer.from_file(str(args.tokenizer))
    unigram = np.stack([markllm_unigram(tok.get_vocab_size(), k) for k in SEEDS], axis=-1)
    lex = source_lexicon(tok)
    zero = np.zeros(3)
    matrix = np.stack([data[f"a1_{k}"] for k in SEEDS], axis=-1)
    table = dict(zip(data["en"], matrix, strict=True))
    for word in lex:
        if word is not None:
            table.setdefault(word, zero)
    weights = dict(unigram=(unigram, None), h2=(table, lex))
    out = dict(model=meta["model"], keys=list(SEEDS), source_sha256=meta["source_sha256"],
               inputs=len(rows), lengths={})
    for length in (8, 16, 24, 32, 64, 96, 128, 192):
        out['lengths'][length] = evaluate(rows, index, weights, tok, length)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "tokenizer", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False)+"\n")
