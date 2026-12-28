"""P7: distil the zero-strength likelihood gradient into a key-free word reader."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy import sparse
from scipy.special import ndtr, softmax
from scipy.stats import norm
from tokenizers import Tokenizer

from research.diffusion.align import dense_ids, digest
from research.prose_token.fit import DATA, TOKENIZER, pairs
from research.prose_token.states import load_states
from research.prose_token.transport import counts, indicator
from wassermark.evaluation import paired_delta
from wassermark.prose_token import VOCAB
from wassermark.wordcode import lexical_text

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ('ar', 'fast')
N_TRAIN, N_TEST, N_DOCS = 64, 512, 24
NAMES = ('constant', 'frequency', 'letters', 'word_start', 'word_end', 'first', 'last',
         'inv_root', 'norm', 'prob_left', 'prob_right', 'vector_left', 'vector_right')
FULL, ABLATION = len(NAMES), 9
TEMP, STRENGTH = .65, 1.35


def linear_part(v):
    scale = np.linalg.norm(v, axis=-1)
    slope = 2*ndtr(np.divide(2.5, scale, out=np.full_like(scale, np.inf), where=scale > 0))-1
    return v*slope[..., None]


def dot_score(v, key):
    scale = np.linalg.norm(v, axis=-1)
    out = np.einsum("...i,...i->...", v, key)
    return np.divide(out, scale, out=np.full_like(scale, -np.inf), where=scale > 0)


def corpus(tok, path):
    train, _ = pairs(path)
    gram = sparse.csr_matrix((VOCAB, VOCAB), dtype=np.float64)
    freq = np.zeros(VOCAB, dtype=np.float64)
    for start in range(0, len(train), 4096):
        texts = [lexical_text(v) for row in train[start:start+4096] for v in row]
        rows = dense_ids(texts, tok)
        seq = np.array([v for row in rows for v in row], dtype=np.int64)
        docs = np.repeat(np.arange(len(rows)), [len(x) for x in rows])
        keep = docs[:-1] == docs[1:]
        freq += np.bincount(seq, minlength=VOCAB)
        left, right = seq[:-1][keep], seq[1:][keep]
        gram += sparse.csr_matrix((np.ones(len(left)), (left, right)), shape=(VOCAB, VOCAB))
    if int(gram.sum()) != int(freq.sum())-sum(
            bool(lexical_text(v)) for row in train for v in row):
        raise ValueError("Unexpected bigram support")
    return gram, freq


class Features:
    def __init__(self, tok, path, table):
        self.tok = tok
        with np.load(table, allow_pickle=False) as arrays:
            self.mapping = arrays['mapping'].astype(np.int64)
            self.basis = arrays['basis'].astype(np.float64)
        self.v = np.zeros((VOCAB, 64))
        known = np.flatnonzero(self.mapping >= 0)
        self.v[known] = self.basis[self.mapping[known]]
        self.link = sparse.csr_matrix((np.ones(len(known)), (known, self.mapping[known])),
                                      shape=(VOCAB, len(self.basis)))
        self.b = linear_part(self.v)
        self.mag = np.linalg.norm(self.b, axis=-1)
        self.leading = np.array([tok.id_to_token(i).startswith("Ġ") for i in range(VOCAB)])
        self.length = np.log1p([len(re.findall("[a-zа-яё]", tok.decode([i]).lower()))
                               for i in range(VOCAB)])
        self.gram, freq = corpus(tok, path)
        self.freq = np.log1p(freq)
        self.rows = 5.+np.asarray(self.gram.sum(1)).ravel()
        self.cols = 5.+np.asarray(self.gram.sum(0)).ravel()
        self.left = (self.gram @ self.b) / self.rows[:, None]
        self.right = (self.gram.T @ self.b) / self.cols[:, None]

    def read(self, texts, controls):
        seqs = dense_ids(texts, self.tok)
        lengths = np.array([len(row) for row in seqs])
        docs = np.repeat(np.arange(len(seqs)), lengths)
        ids = np.array([v for row in seqs for v in row], dtype=np.int64)
        first = np.r_[True, docs[:-1] != docs[1:]]
        last = np.r_[docs[:-1] != docs[1:], True]
        prev, following = np.roll(ids, 1), np.roll(ids, -1)
        left_prob = np.asarray(self.gram[prev, ids]).ravel() / self.rows[prev]
        right_prob = np.asarray(self.gram[ids, following]).ravel() / self.cols[following]
        left_prob[first] = 0.
        right_prob[last] = 0.
        code = docs*VOCAB+self.mapping[ids]
        _, loc, total = np.unique(code, return_inverse=True, return_counts=True)
        inv_root = 1./np.sqrt(total[loc])
        def aggregate(x, weights, vectors):
            z = sparse.csr_matrix((np.asarray(weights, dtype=float), (docs, x)),
                                  shape=(len(seqs), VOCAB))
            return z @ vectors
        scalar = (np.ones(len(ids)), self.freq[ids], self.length[ids],
                  first | self.leading[ids], last | self.leading[following],
                  first, last, inv_root, self.mag[ids], left_prob, right_prob)
        vectors = [aggregate(ids, s, self.b) for s in scalar]
        vectors.extend([aggregate(prev, ~first, self.left), aggregate(following, ~last, self.right)])
        data = np.stack(vectors, axis=1)
        if not controls:
            return data, {}
        leading = dense_ids([" "+t if t else "" for t in texts], self.tok)
        unique = indicator((counts(seqs)+counts(leading))@self.link)
        return data, dict(primary=unique@self.basis, sqrt=aggregate(ids, inv_root, self.v),
                          centred=vectors[0]-.5*(vectors[-2]+vectors[-1]))


@dataclass
class Teacher:
    tok: Tokenizer
    ids: np.ndarray
    raw: np.ndarray
    lengths: np.ndarray
    expected: np.ndarray
    vectors: np.ndarray
    b: np.ndarray

    @classmethod
    def create(cls, features, trace, family):
        ids, logits, lengths = load_states(trace, family)
        raw = logits/TEMP
        p = softmax(raw, axis=-1)
        expected = np.einsum('pi,pid->pd', p, features.b[ids])
        expectation = np.add.reduceat(expected, np.r_[0, np.cumsum(lengths)[:-1]], axis=0)
        return cls(features.tok, ids, raw, np.asarray(lengths), expectation,
                   features.v[ids], features.b)

    def simulate(self, uniforms, key=None):
        raw = self.raw[None]
        if key is not None:
            score = np.einsum('pid,kd->kpi', self.vectors, key)
            raw = raw+STRENGTH*np.clip(score, -2.5, 2.5)
        cdf = softmax(raw, axis=-1).cumsum(-1)
        cdf[..., -1] = 1.
        chosen = np.argmax(cdf > uniforms[..., None], axis=-1)
        ids = self.ids[np.arange(len(self.ids)), chosen]
        cuts = np.cumsum(self.lengths)[:-1]
        generated = np.add.reduceat(self.b[ids], np.r_[0, cuts], axis=1)
        residual = (generated-self.expected).reshape(-1, 64)
        raw_texts = self.tok.decode_batch([part.tolist() for row in ids for part in np.split(row, cuts)])
        texts = [lexical_text(s) for s in raw_texts]
        return texts, residual


def fit(data, targets):
    """Normalise each column on training rows only. Return unscaled parameters."""
    m, p, _ = data.shape
    scale = np.maximum(1e-8, np.sqrt(np.einsum('nkd,nkd->k', data, data)/m))
    scaled = data / scale[None, :, None]
    gram = np.einsum('nid,njd->ij', scaled, scaled)/m
    rhs = np.einsum('nid,nd->i', scaled, targets)/m
    return np.linalg.solve(gram+.01*np.eye(p), rhs) / scale


def train(feats, teachers):
    rng = np.random.default_rng(73900)
    x, y = [], []
    for family in FAMILIES:
        teacher = teachers[family]
        texts, target = teacher.simulate(rng.random((N_TRAIN, len(teacher.ids))))
        data, _ = feats.read(texts, False)
        x.append(data)
        y.append(target)
    x, y = np.concatenate(x), np.concatenate(y)
    fold = np.arange(len(y)) % N_DOCS // 6
    coefficients = {}
    for method, k in (('p7', FULL), ('ablation', ABLATION)):
        weights = []
        for j in range(4):
            keep = fold != j
            if np.sum(keep) != 36*N_TRAIN:
                raise ValueError("Incorrect training source count")
            weights.append(fit(x[keep, :k], y[keep]))
        coefficients[method] = np.asarray(weights)
    return coefficients


def test(feats, teacher, coeff, rng):
    keys = np.stack([np.random.default_rng(73100+j).standard_normal(64) for j in range(N_TEST)])
    uniforms = rng.random((N_TEST, len(teacher.ids)))
    rows = {}
    for begin in range(0, N_TEST, 32):
        key = keys[begin:begin+32]
        u = uniforms[begin:begin+32]
        fold = np.arange(len(key)*N_DOCS) % N_DOCS // 6
        for cond in ('null', 'marked'):
            texts, oracle = teacher.simulate(u, key if cond == 'marked' else None)
            features, directions = feats.read(texts, True)
            directions['hidden'] = oracle
            for method, w in coeff.items():
                directions[method] = np.einsum('nkd,nk->nd', features[:, :w.shape[1]], w[fold])
            for method, a in directions.items():
                z = dot_score(a.reshape(len(key), N_DOCS, 64), key[:, None, :])
                rows.setdefault(method, {}).setdefault(cond, []).append(z)
    return {method: {k: np.concatenate(v) for k, v in cells.items()}
            for method, cells in rows.items()}


def aggregation(values):
    out, approvals = {}, {}
    for method, cond in values.items():
        cell = {}
        for alpha in (.01, .001):
            cutoff = float(norm.isf(alpha))
            a, b = cond['marked'] >= cutoff, cond['null'] >= cutoff
            cell[str(alpha)] = dict(tpr=float(a.mean()), fpr=float(b.mean()),
                    tp=int(a.sum()), fp=int(b.sum()), n=int(a.size),
                    tpr_mc_se=float(a.mean(1).std(ddof=1)/np.sqrt(len(a))),
                    fpr_mc_se=float(b.mean(1).std(ddof=1)/np.sqrt(len(b))))
            if alpha == .01:
                approvals[method] = a.mean(0)
        cell['missing'] = int(np.sum(~np.isfinite(cond['marked'])))
        cell['mean_score'] = float(np.mean(np.where(np.isfinite(cond['marked']), cond['marked'], 0)))
        out[method] = cell
    out['passed'] = bool(out['p7']['0.01']['fpr'] <= .015 and all(
        np.mean(approvals['p7']-approvals[name]) >= .02 for name in ('primary', 'sqrt')))
    return out, approvals


def run(args):
    record = json.loads((ROOT/'research/diffusion/greedy_eval.json').read_text())
    for name, actual in record['inputs_sha256'].items():
        if digest(args.trace/name) != actual:
            raise ValueError("Unknown frozen state file")
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError("Unknown tokenizer")
    sources = []
    for family in FAMILIES:
        sources.append([row['source'] for n in range(0, N_DOCS, 4)
                        for row in json.loads((args.trace/f"{family}-{n:02}.json").read_text())])
    if len(set(sources[0])) != N_DOCS or sources[0] != sources[1]:
        raise ValueError("Source pairing failed")
    start = time.process_time()
    feats = Features(Tokenizer.from_file(str(args.tokenizer)), args.data, args.table)
    teachers = {name: Teacher.create(feats, args.trace, name) for name in FAMILIES}
    print('Features loaded', time.process_time()-start, flush=True)
    coeff = train(feats, teachers)
    out = dict(table_sha256=digest(args.table), data_sha256=DATA, tokenizer_sha256=TOKENIZER,
               n_sources=N_DOCS, n_train_per_source=N_TRAIN, n_test_keys=N_TEST, n_features=FULL,
               feature_order=list(NAMES), coefficients={name: val.tolist() for name, val in coeff.items()},
               n_bigram_types=feats.gram.nnz, families={})
    print('Training complete', time.process_time()-start, flush=True)
    rng = np.random.default_rng(73910)
    stored = []
    for family in FAMILIES:
        values = test(feats, teachers[family], coeff, rng)
        result, votes = aggregation(values)
        out['families'][family] = result
        stored.append(votes)
        print(family, {key: (round(val['0.01']['tpr'], 5), round(val['0.01']['fpr'], 5))
                       for key, val in result.items() if isinstance(val, dict)}, flush=True)
    mean = {key: .5*(stored[0][key]+stored[1][key]) for key in stored[0]}
    out['paired'] = {key: paired_delta(mean['p7'], val, sources[0], seed=73110, draws=5000)
                     for key, val in mean.items() if key != 'p7'}
    out['passed'] = bool(out['paired']['sqrt']['lo'] > 0 and
                         all(row['passed'] for row in out['families'].values()))
    out['cpu_seconds'] = time.process_time()-start
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'data', 'tokenizer', 'table', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False)+'\n')
