"""H2a: learn token shifts from two disjoint halves of a parallel corpus.

Run from repository root with PYTHONPATH=src. The --external switch tests the
previously frozen table on WMT16, without reading any OPUS-100 training data.
No translated test text or model weights are written to the project.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import re
import time
import unicodedata

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
from tokenizers import Tokenizer

SEEDS = (17, 43, 101)
ALPHA = 2.5
MIN_FREQ = 5
N_TRAIN, N_DEV = 100_000, 10_000
WORD = re.compile(r"[^\W\d_]{2,}")
BPE_WORD = re.compile(r"Ġ?([A-Za-z]{2,})$")
OPUS_SHA256 = "496a8ce873740047105f4cc9b503c94f78e8446ad02b48d24d137b54cd8f4aec"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(text):
    return " ".join(re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).split())


def unique_pairs(items, seen_en, seen_de):
    for item in items:
        en, de = item["en"], item["de"]
        x, y = canonical(en), canonical(de)
        if x in seen_en or y in seen_de:
            continue
        if not (5 <= len(x.split()) <= 70 and 5 <= len(y.split()) <= 70):
            continue
        seen_en.add(x)
        seen_de.add(y)
        yield en, de


def train_dev(path, wmt):
    import pyarrow.parquet as pq

    if digest(path) != OPUS_SHA256:
        raise ValueError("OPUS-100 revision differs from the preregistered file")
    pf = pq.ParquetFile(path)
    rows = (r["translation"] for b in pf.iter_batches(1000, use_threads=False) for r in b.to_pylist())
    seen_en = {canonical(r["en"]) for r in wmt}
    seen_de = {canonical(r["de"]) for r in wmt}
    train = list(unique_pairs(itertools.islice(rows, N_TRAIN), seen_en, seen_de))
    dev = list(unique_pairs(itertools.islice(rows, N_DEV), seen_en, seen_de))
    return train, dev


def markllm_unigram(vocab, seed):
    """Match MarkLLM's UnigramUtils for gamma=0.5, retaining odd vocab handling."""
    raw = hashlib.sha256(np.int64(seed).tobytes()).digest()[:4]
    rng = np.random.default_rng(int.from_bytes(raw, "little"))
    mask = np.arange(vocab) < int(vocab * 0.5)
    rng.shuffle(mask)
    return 2.0 * mask - 1.0


def source_lexicon(tok):
    features = []
    for i in range(tok.get_vocab_size()):
        m = BPE_WORD.fullmatch(tok.id_to_token(i))
        features.append(m.group(1).lower() if m else None)
    return features


def dense_ids(texts, tok):
    return [enc.ids for enc in tok.encode_batch(list(texts), add_special_tokens=False)]


def lexicalize(pairs, tok, include_raw=False):
    en, de = zip(*pairs)
    lex = source_lexicon(tok)
    src = dense_ids(en, tok)
    x = [[lex[t] for t in s if lex[t] is not None] for s in src]
    y = [WORD.findall(s.lower()) for s in de]
    return (x, y, src, dense_ids(de, tok)) if include_raw else (x, y)


def vocabulary(sentences):
    counts = Counter(itertools.chain.from_iterable(sentences))
    return {f: i for i, f in enumerate(sorted(k for k in counts if counts[k] >= MIN_FREQ))}


def matrix(sentences, vocab):
    """CSR counts divided by sqrt(number of all features, including unknowns)."""
    ptr = [0]
    cols = []
    for row in sentences:
        cols.extend(vocab[t] for t in row if t in vocab)
        ptr.append(len(cols))
    bag = sparse.csr_matrix(
        (np.ones(len(cols)), np.array(cols, dtype=np.int32), np.array(ptr)),
        shape=(len(sentences), len(vocab)),
    )
    bag.sum_duplicates()
    freq = np.asarray(bag.sum(axis=0)).ravel()
    length = np.sqrt(np.array([len(row) for row in sentences], dtype=np.float64))
    scaled = bag.multiply(1.0 / np.maximum(length[:, None], 1.0)).tocsr()
    return scaled, length, freq


class Ridge:
    """Ridge on R X with R = I - v v^T and v proportional to sqrt(length).

    Never materializes a vocabulary-by-vocabulary matrix. The diagonal is used
    only as a preconditioner. The normal equations include off-diagonal terms.
    """

    def __init__(self, x, length, alpha=ALPHA):
        self.x = x
        self.xt = x.T.tocsr()
        self.v = length / np.linalg.norm(length)
        self.alpha = alpha
        self.dim = x.shape[1]
        diag = np.asarray(x.power(2).sum(axis=0)).ravel() - (self.xt @ self.v) ** 2 + alpha
        shape = (self.dim, self.dim)
        self.h = LinearOperator(shape, matvec=self._mul, dtype=np.float64)
        self.m = LinearOperator(shape, matvec=lambda z: z / diag, dtype=np.float64)

    def center(self, z):
        return z - self.v * (self.v @ z)

    def project(self, w):
        return self.center(self.x @ w)

    def _mul(self, w):
        return self.xt @ self.project(w) + self.alpha * w

    def fit(self, z):
        w, info = cg(self.h, self.xt @ self.center(z), M=self.m, rtol=1e-6, maxiter=200)
        if info != 0:
            raise RuntimeError(f"CG did not converge: {info}")
        return w


def standardize(w, freq):
    """Bound gross outliers before the final variance calibration."""
    def norm(a):
        centered = a - np.average(a, weights=freq)
        sd = np.sqrt(np.average(centered**2, weights=freq))
        if sd < 1e-10:
            raise ValueError("No empirical variance in fitted table")
        return centered / sd

    return norm(norm(w).clip(-2.0, 2.0))


def fit(pairs, tok, output):
    src, tgt = lexicalize(pairs, tok)
    vx, vy = vocabulary(src), vocabulary(tgt)
    x, nx, fx = matrix(src, vx)
    y, ny, fy = matrix(tgt, vy)
    a, b = slice(0, None, 2), slice(1, None, 2)
    xa, xb = Ridge(x[a], nx[a]), Ridge(x[b], nx[b])
    ya, yb = Ridge(y[a], ny[a]), Ridge(y[b], ny[b])
    names = sorted(set(vx) | set(vy))
    tables = {"en": np.array(list(vx)), "de": np.array(list(vy))}
    for key in SEEDS:
        rng = np.random.default_rng(key)
        bits = dict(zip(names, rng.choice([-1.0, 1.0], size=len(names)), strict=True))
        a0 = standardize(np.array([bits[w] for w in vx]), fx)
        b_random = standardize(np.array([bits[w] for w in vy]), fy)
        b0 = standardize(ya.fit(xa.project(a0)), fy)
        a1 = standardize(xb.fit(yb.project(b0)), fx)
        b1 = standardize(ya.fit(xa.project(a1)), fy)
        for tag, arr in [("a0", a0), ("b_random", b_random), ("b0", b0), ("a1", a1), ("b1", b1)]:
            tables[f"{tag}_{key}"] = arr
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **tables)
    return {"en_features": len(vx), "de_features": len(vy), "table_sha256": digest(output)}


def token_weights(table, tok, name="a1", key=17):
    by_name = dict(zip(table["en"], table[f"{name}_{key}"], strict=True))
    return np.array([by_name.get(w, 0.0) for w in source_lexicon(tok)])


def sum_scores(ids, table):
    return np.array([table[s].sum() / np.sqrt(max(len(s), 1)) for s in ids])


def paired_scores(pairs, table, tok):
    src, tgt, en_ids, de_ids = lexicalize(pairs, tok, include_raw=True)
    x, _, _ = matrix(src, {w: i for i, w in enumerate(table["en"])})
    y, _, _ = matrix(tgt, {w: i for i, w in enumerate(table["de"])})
    out = {}
    for key in SEEDS:
        uni = markllm_unigram(tok.get_vocab_size(), key)
        a0, a1 = x @ table[f"a0_{key}"], x @ table[f"a1_{key}"]
        b1 = y @ table[f"b1_{key}"]
        rnd = np.random.default_rng(77 + key).permutation(b1)
        out[key] = {
            "unigram": (sum_scores(en_ids, uni), sum_scores(de_ids, uni)),
            "lexical_random": (a0, y @ table[f"b_random_{key}"]),
            "one_way": (a0, y @ table[f"b0_{key}"]),
            "h2": (a1, b1),
            "shuffled": (a1, rnd),
        }
    return out


def corr(x, y):
    x, y = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    return (x * y).sum(-1) / np.sqrt((x * x).sum(-1) * (y * y).sum(-1))


def evaluate(pairs, tables, tok):
    scores = paired_scores(pairs, tables, tok)
    labels = list(scores[SEEDS[0]])
    xy = np.array([list(r.values()) for r in scores.values()])
    x, y = xy[:, :, 0], xy[:, :, 1]
    point = corr(x, y)
    rng = np.random.default_rng(5231)
    bs = np.array([
        corr(x[..., idx], y[..., idx]).mean(axis=0)
        for _ in range(500)
        for idx in [rng.integers(len(pairs), size=len(pairs))]
    ])
    report = {}
    for col, label in enumerate(labels):
        report[label] = {
            "seed_r": point[:, col].tolist(),
            "mean_r": float(point[:, col].mean()),
            "ci95_mean": np.quantile(bs[:, col], [0.025, 0.975]).tolist(),
        }
    delta = report["h2"]["mean_r"] - report["one_way"]["mean_r"]
    report["gain_h2_vs_one_way"] = {
        "mean": delta,
        "ci95": np.quantile(bs[:, labels.index("h2")] - bs[:, labels.index("one_way")], [0.025, 0.975]).tolist(),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opus", type=Path)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--wmt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    wmt = [json.loads(s) for s in args.wmt.read_text().splitlines()]
    result = {
        "keys": SEEDS,
        "wmt_sha256": digest(args.wmt),
        "tokenizer_sha256": digest(args.tokenizer),
        "alpha": ALPHA, "min_freq": MIN_FREQ,
    }
    if args.external:
        result.update(dataset="WMT16", table_sha256=digest(args.tables))
        evaluation = list(unique_pairs(wmt, set(), set()))
    else:
        if not args.opus:
            parser.error("--opus required for the internal test")
        training, evaluation = train_dev(args.opus, wmt)
        result.update(dataset="OPUS-100", n_train=len(training), opus_sha256=OPUS_SHA256)
        print(f"Fitting {len(training)} pairs. Evaluating {len(evaluation)}.", flush=True)
        start = time.perf_counter()
        result.update(fit(training, tok, args.tables))
        print(f"Fit in {time.perf_counter() - start:.1f} s", flush=True)
    with np.load(args.tables, allow_pickle=False) as data:
        stats = evaluate(evaluation, dict(data), tok)
    result.update(n_pairs=len(evaluation), statistics=stats)
    out = json.dumps(result, indent=2, allow_nan=False)
    args.results.parent.mkdir(exist_ok=True, parents=True)
    args.results.write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
