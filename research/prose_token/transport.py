"""P2g. Project raw generator IDs onto the lexical reader before drawing a key."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy import sparse
from tokenizers import Tokenizer

from research.diffusion.align import dense_ids, digest
from research.prose_token.fit import DATA, TOKENIZER, pairs
from wassermark.prose_token import VOCAB
from wassermark.wordcode import lexical_text


def counts(rows):
    lengths = np.array([len(row) for row in rows], dtype=np.int64)
    cols = np.array([v for row in rows for v in row], dtype=np.int64)
    if np.any((cols < 0) | (cols >= VOCAB)):
        raise ValueError("Unexpected special token")
    out = sparse.csr_matrix((np.ones(len(cols)), cols, np.r_[0, lengths.cumsum()]),
                            shape=(len(rows), VOCAB))
    out.sum_duplicates()
    out.sort_indices()
    return out


def indicator(x):
    y = x.tocsr(copy=True)
    y.sum_duplicates()
    y.eliminate_zeros()
    y.data.fill(1.)
    return y


def projection(tok):
    alpha = re.compile('[a-zа-яё]')
    active, texts = [], []
    for i in range(VOCAB):
        piece = tok.decode([i])
        text = lexical_text(piece)
        if not text or '\ufffd' in piece:
            continue
        lead = "" if alpha.match(piece.lower()) else " "
        active.append(i)
        texts.append(lead+text)
    codes = dense_ids(texts, tok)
    rows = [[] for _ in range(VOCAB)]
    for i, ids in zip(active, codes, strict=True):
        rows[i] = ids
    matrix = counts(rows)
    matrix.data /= np.repeat(np.maximum(1., np.asarray(matrix.sum(1)).ravel()), np.diff(matrix.indptr))
    if not np.allclose(np.asarray(matrix.sum(1)).ravel()[active], 1.):
        raise ValueError("Row normalisation failed")
    return matrix


def evaluate(a, b):
    """Cosine, centred in a fixed-size green mask, uncentred for Gaussian."""
    if sparse.issparse(a):
        if not sparse.issparse(b) or a.shape != b.shape or a.shape[1] != VOCAB:
            raise ValueError("Expected sparse vocabulary matrices")
        def dot(x, y):
            return np.asarray(x.multiply(y).sum(1)).ravel() - (
                np.asarray(x.sum(1)).ravel()*np.asarray(y.sum(1)).ravel()/VOCAB)
    else:
        def dot(x, y):
            return np.einsum("ij,ij->i", x, y)
    ab = dot(a, b)
    norm = np.sqrt(np.maximum(0., dot(a, a))*np.maximum(0., dot(b, b)))
    ok = norm > 0
    values = np.divide(ab, norm, out=np.zeros_like(ab), where=ok)
    return dict(n=len(ok), usable=int(ok.sum()), coverage=float(ok.mean()), cosine=float(values.mean()),
                conditional_cosine=float(values[ok].mean()), halves=[float(t.mean())
                for t in np.array_split(values, 2)])


def rank(z):
    norm = np.linalg.norm(z, axis=1)
    z = z[norm > 0] / norm[norm > 0, None]
    cov = z.T@z / len(z)
    return float(np.trace(cov)**2/np.sum(cov**2))


def projected_change(before, after):
    return dict(before=before, after=after, gain=after['cosine']-before['cosine'],
                passed=bool(after['cosine']-before['cosine'] >= .05 and
                            after['coverage'] >= before['coverage']-.01))


def run(args):
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError("Unexpected BPE vocabulary")
    tok = Tokenizer.from_file(str(args.tokenizer))
    _, _, test = pairs(args.data, extra=5_000, offset=10_512)
    with np.load(args.table, allow_pickle=False) as data:
        if str(data["version"]) != "P2-1":
            raise ValueError("Expected P2c")
        raw_map = data["mapping"]
        basis = data["basis"].astype(np.float64)
    valid = np.flatnonzero(raw_map >= 0)
    mapping = sparse.csr_matrix((np.ones(len(valid)), (valid, raw_map[valid])),
                                shape=(VOCAB, len(basis)))
    a = projection(tok)
    if args.projection_out:
        sparse.save_npz(args.projection_out, a)
    out = dict(data_sha256=DATA, tokenizer_sha256=TOKENIZER, table_sha256=digest(args.table),
               active_rows=int(np.count_nonzero(np.diff(a.indptr))), entries=int(a.nnz), n=len(test))
    vectors = []
    for ix, lang in enumerate(("en", "ru")):
        texts = [row[ix] for row in test]
        canonical = [lexical_text(t) for t in texts]
        x = counts(dense_ids(texts, tok))
        xp = x@a
        y = counts(dense_ids(canonical, tok))
        lead = counts(dense_ids([" "+t if t else "" for t in canonical], tok))
        yu = indicator(y)
        yh = indicator((y+lead)@mapping)@basis
        vectors.append(yh)
        uni = projected_change(evaluate(x, yu), evaluate(xp, yu))
        h2 = projected_change(evaluate((x@mapping)@basis, yh), evaluate((xp@mapping)@basis, yh))
        out[lang] = dict(unigram=uni, h2=h2, h2_effective_rank=rank(yh))
    x, y = vectors
    shuffled = y[np.random.default_rng(814).permutation(len(y))]
    out['cross_language_h2'] = dict(paired=evaluate(x, y), shuffled=evaluate(x, shuffled))
    out['passed'] = {name: all(out[lang][name]['passed'] for lang in ('en', 'ru'))
                     for name in ('unigram', 'h2')}
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "data", "table", "out"):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--projection-out', type=Path)
    args = p.parse_args()
    result = run(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result["passed"])
