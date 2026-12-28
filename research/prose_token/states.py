"""P2f. Matched sampling on stored conditional states, never recursive generation."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import rel_entr, softmax
from scipy.stats import norm
from tokenizers import Tokenizer

from research.diffusion.align import dense_ids, digest
from research.prose_token.fit import TOKENIZER
from research.prose_token.power import divergence, threshold, upper
from research.prose_token.transport import counts, indicator, projection
from wassermark.prose_token import VOCAB, _unigram
from wassermark.wordcode import lexical_text

N_KEYS, N_DOCS = 64, 24
ROOT = Path(__file__).resolve().parents[2]
Z99 = float(norm.isf(.01))


def load_states(path, family):
    ids, values, n = [], [], []
    for offset in range(0, 24, 4):
        docs = json.loads((path/f"{family}-{offset:02}.json").read_text())
        with np.load(path/f"{family}-{offset:02}.npz", allow_pickle=False) as states:
            data = dict(states)
        for rid, doc in enumerate(docs):
            length = len(doc['ids'])
            ix = np.flatnonzero(data['row'] == rid)
            ix = ix[np.argsort(data['position'][ix])[:length]]
            if (not length or not np.array_equal(data['position'][ix], np.arange(length))
                    or not np.array_equal(data['ids'][ix, 0], doc['ids'])):
                raise ValueError("Non-reproducible visible states")
            ids.append(data['ids'][ix, :16])
            values.append(data['logits'][ix, :16])
            n.append(length)
    ids = np.concatenate(ids)
    values = np.concatenate(values).astype(np.float64)
    values[ids >= VOCAB] = -np.inf
    if len(n) != N_DOCS or np.any(~np.isfinite(values[:, 0])):
        raise ValueError("Expected 24 nonempty ordinary prefixes")
    return ids.clip(max=VOCAB-1), values, n


def keyset(first_key, method, basis, mapping):
    if method == 'unigram':
        w = np.stack([_unigram(k).astype(np.float32) for k in range(first_key, first_key+N_KEYS)])
        return w, w
    g = np.stack([np.random.default_rng(k).standard_normal(64)
                  for k in range(first_key, first_key+N_KEYS)])
    w = np.asarray(mapping @ np.clip(basis@g.T, -2.5, 2.5), dtype=np.float32).T
    return w, g


def info(base, shift, strength):
    """Joint KL for random key and a uniformly selected document."""
    p = softmax(base, axis=-1)
    q = softmax(base+strength*shift, axis=-1)
    kl = rel_entr(q, p).sum(-1)
    return float(kl.mean()), p, q


def match_kl(base, before, after):
    target = info(base, before, 1.35)[0]
    lo, hi = 0., 4.
    if info(base, after, hi)[0] < target:
        return None
    for _ in range(24):
        mid = (lo+hi)/2
        if info(base, after, mid)[0] < target:
            lo = mid
        else:
            hi = mid
    return hi


def draw(tok, ids, n, q, uniforms):
    cdf = q.cumsum(axis=-1)
    cdf[..., -1] = 1.
    sampled = np.argmax(cdf > uniforms[..., None], axis=-1)
    selected = ids[np.arange(len(ids)), sampled]
    texts = tok.decode_batch([row.tolist() for row in selected.reshape(-1, sum(n))
                              for row in np.split(row, np.cumsum(n)[:-1])])
    return [lexical_text(s) for s in texts], sum('\ufffd' in s for s in texts)


@lru_cache(maxsize=None)
def hits_for(n):
    hits, _ = threshold(n, .01) if n > 0 else (None, 0.)
    return int(hits) if hits is not None else int(n+1)


def detect(tok, texts, key, method, mapping, basis):
    k = np.repeat(np.arange(N_KEYS), N_DOCS)
    first = counts(dense_ids(texts, tok))
    if method == "unigram":
        x = indicator(first)
        n = np.diff(x.indptr)
        r = np.repeat(np.arange(len(n)), n)
        ok = key[k[r], x.indices] > 0
        hits = np.bincount(r[ok], minlength=len(n))
        p = (VOCAB//2)/VOCAB
        sd = np.sqrt(n*p*(1-p)*(VOCAB-n)/(VOCAB-1))
        z = np.divide(hits-n*p, sd, out=np.zeros(len(sd)), where=sd > 0)
        return dict(primary=(z, hits >= np.array([hits_for(i) for i in n]), n))
    second = counts(dense_ids([" "+t if t else "" for t in texts], tok))
    result = {}
    root = first@mapping
    root.data = np.sqrt(root.data)
    for name, x in (("primary", indicator((first+second)@mapping)), ("sqrt", root)):
        v = x@basis
        length = np.linalg.norm(v, axis=1)
        z = np.divide((v*key[k]).sum(axis=1), length, out=np.zeros(len(v)), where=length > 0)
        result[name] = z, z >= Z99, np.diff(x.indptr)
    return result


def estimate(point, baseline):
    z, reject, n = point
    z0, null, _ = baseline
    def se(terms):
        return float(np.mean(terms.reshape(N_KEYS, N_DOCS), axis=1).std(ddof=1)/np.sqrt(N_KEYS))
    return dict(mean_score=float(z.mean()), gain=float((z-z0).mean()), gain_mc_se=se(z-z0),
                reject=float(reject.mean()), null=float(null.mean()), reject_mc_se=se(reject),
                n_rejected=int(reject.sum()), n_null=int(null.sum()),
                mean_units=float(n.mean()), empty=int(np.sum(n == 0)))


def evaluate(tok, states, shift, key, method, mapping, basis, temp, strengths, uniforms):
    ids, logits, n = states
    base = logits/temp
    cells, null, rejects = {}, None, {}
    for strength in [0., *strengths]:
        kl, p, q = info(base, shift, strength)
        if not strength:
            p99 = float(np.mean(p.max(-1) >= .99))
        texts, broken = draw(tok, ids, n, q, uniforms)
        read = detect(tok, texts, key, method, mapping, basis)
        if not strength:
            null = read
            continue
        joint = kl*sum(n)/len(n)
        cell = dict(strength=strength, kl_per_position=kl, kl_per_document=joint,
                    tv_per_position=float(np.mean(np.abs(q-p).sum(axis=-1)*.5)),
                    null_p_top_ge_99=p99, n_doc_keys=len(texts), broken_utf8=broken,
                    estimated_cap_at_1pct=upper(.01, joint),
                    extrapolated_cap_at_1pct={str(m): upper(.01, kl*m) for m in (100, 192)},
                    necessary_100_token_kl_for_half_power=bool(100*kl >= divergence(.5, .01)))
        cell.update({name: estimate(value, null[name]) for name, value in read.items()})
        cells[str(strength)] = cell
        rejects[str(strength)] = read['primary'][1]
    return cells, rejects


def delta(x, y):
    d = (x.astype(float)-y).reshape(N_KEYS, N_DOCS).mean(1)
    return dict(difference=float(np.mean(d)), mc_se=float(np.std(d, ddof=1)/np.sqrt(N_KEYS)))


def run(args):
    record = json.loads((ROOT/"research/diffusion/greedy_eval.json").read_text())
    for name, actual in record['inputs_sha256'].items():
        if digest(args.trace/name) != actual:
            raise ValueError("Unknown frozen state file")
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError("Unrecognised tokenizer")
    tok = Tokenizer.from_file(str(args.tokenizer))
    table_hash = digest(args.table)
    with np.load(args.table, allow_pickle=False) as data:
        raw = data['mapping']
        basis = data['basis'].astype(np.float64)
    known = np.flatnonzero(raw >= 0)
    mapping = sparse.csr_matrix((np.ones(len(known)), (known, raw[known])),
                                shape=(VOCAB, len(basis)))
    out = dict(n_keys=N_KEYS, n_documents=N_DOCS, train_first=32100, test_first=32200,
               uniforms=8220, table_sha256=table_hash, tokenizer_sha256=TOKENIZER, families={})
    rng = np.random.default_rng(8220)
    proj = projection(tok)
    for family in ('ar', 'fast'):
        states = load_states(args.trace, family)
        ids, logits, n = states
        active, rev = np.unique(ids, return_inverse=True)
        rev = rev.reshape(ids.shape)
        a = proj[active]
        uniforms = rng.random((N_KEYS, len(ids)))
        result = dict(positions=sum(n), mean_length=float(np.mean(n)))
        out['families'][family] = result
        for method in ('unigram', 'h2'):
            w, key = keyset(32100, method, basis, mapping)
            shift = w[:, ids].astype(np.float64)
            result[method] = {}
            for temp in (.5, .65):
                cells, _ = evaluate(tok, states, shift, key, method, mapping, basis, temp,
                                    [.85, 1.35, 1.8], uniforms)
                result[method][str(temp)] = cells
                x = cells['1.35']
                print(family, method, temp, x['kl_per_position'], x['primary'], flush=True)
            if method == 'unigram':
                other = (a @ w.T).T[:, rev]
                matched = match_kl(logits/.65, shift, other)
                result['projection_strength'] = matched
            del w, key, shift
        if matched is None:
            result["projection_passed"] = False
            continue
        w, key = keyset(32200, 'unigram', basis, mapping)
        shift = w[:, ids].astype(np.float64)
        other = (a @ w.T).T[:, rev]
        hold = rng.random((N_KEYS, len(ids)))
        orig, baseline = evaluate(tok, states, shift, key, 'unigram', mapping, basis, .65, [1.35], hold)
        changed, test = evaluate(tok, states, other, key, 'unigram', mapping, basis, .65,
                                 [1.35, matched], hold)
        diff = {k: delta(value, baseline["1.35"]) for k, value in test.items()}
        result['heldout'] = dict(native=orig, projected=changed, difference=diff)
        result['projection_passed'] = bool(diff[str(matched)]['difference'] >= .01)
        print(family, 'heldout', matched, diff, flush=True)
        del w, key, shift
    out['passed'] = all(fam['projection_passed'] for fam in out['families'].values())
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'tokenizer', 'table', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False)+'\n')
