"""P8a. Exact budgets and ideal EXP power on visible frozen AR/Fast decisions."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import digamma, entr, gammaincc, rel_entr, softmax

from research.diffusion.align import digest
from research.prose_token.power import upper
from wassermark.prose_token import VOCAB

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ('ar', 'fast')
CONFIGS = ((.65, 16, False), (.65, 32, True), (.9, 32, True),
           (.9, 16, False), (.9, 32, False), (.9, 64, False))
N = 4096


def verify(trace):
    record = json.loads((ROOT/'research/diffusion/greedy_eval.json').read_text())
    for name, actual in record['inputs_sha256'].items():
        if digest(trace/name) != actual:
            raise ValueError("Unexpected frozen state file")
    return digest(trace/'stats.json')


@dataclass
class Document:
    source: str
    ids: np.ndarray
    raw: np.ndarray
    steps: np.ndarray

    @property
    def allowed(self):
        return self.steps == np.maximum.accumulate(self.steps)

    def distribution(self, temp, k, filters=False):
        z = self.raw.copy()
        z[:, k:] = -np.inf
        if filters:
            p = softmax(z, axis=1)
            mask = (np.cumsum(p, axis=1)-p >= .9) | (p < .05*p[:, :1])
            z[mask] = -np.inf
        return softmax(z/temp, axis=1)


def documents(trace, family):
    result = []
    for offset in range(0, 24, 4):
        docs = json.loads((trace/f'{family}-{offset:02}.json').read_text())
        with np.load(trace/f'{family}-{offset:02}.npz', allow_pickle=False) as states:
            data = dict(states)
        for rid, doc in enumerate(docs):
            length = len(doc['ids'])
            ix = np.flatnonzero(data['row'] == rid)
            ix = ix[np.argsort(data['position'][ix])[:length]]
            ids = data['ids'][ix].astype(np.int64)
            if (not length or not np.array_equal(data['position'][ix], np.arange(length))
                    or not np.array_equal(ids[:, 0], doc['ids']) or np.any(ids[:, 0] >= VOCAB)):
                raise ValueError("Unexpected visible sequence")
            raw = data['logits'][ix].astype(np.float64)
            raw[ids >= VOCAB] = -np.inf
            result.append(Document(doc['source'], ids, raw, data['step'][ix]))
    if len(result) != 24 or len({d.source for d in result}) != len(result):
        raise ValueError("Unexpected document count")
    return result


def fisher(exponential):
    """-log(1-U) from the exponential -log U."""
    return -np.log(-np.expm1(-exponential))


def pvalue(exponential):
    n = exponential.shape[-1]
    if not n:
        return np.ones(exponential.shape[:-1])
    return gammaincc(n, fisher(exponential).sum(-1))


def categorical(p, u):
    return np.stack([np.searchsorted(np.cumsum(row), vec, side='right').clip(max=p.shape[1]-1)
                     for row, vec in zip(p, u.T, strict=True)], axis=1)


def diagnostic(doc, p):
    entropy = entr(p).sum(1)
    gini = 1.-(p**2).sum(1)
    regret = doc.raw[:, :1]-doc.raw
    p0 = doc.distribution(.65, 64)
    safe = np.where(p > 0, p, 1.)
    mean = (p*(digamma(1.+1./safe)+np.euler_gamma)).sum(-1)
    return dict(top=p[:, 0], deterministic=p[:, 0] >= .99, entropy=entropy, gini=gini,
                selected_kl=entropy-gini, allowed=doc.allowed, mean_fisher=mean,
                regret=(np.where(np.isfinite(regret), regret, 0.)*p).sum(1),
                rare=(p*(regret > np.log(10.))).sum(1),
                kl_ref_65=rel_entr(p, p0).sum(1), allowed_kl=(entropy-gini)*doc.allowed,
                allowed_entropy=entropy*doc.allowed)


def ideal(doc, p, u, t):
    ix = categorical(p, u)
    winning = p[np.arange(len(p)), ix]
    if (winning <= 0).any():
        raise ValueError("Sampled a zero-probability candidate")
    pvals = pvalue(winning*t)
    return pvals, float(fisher(winning*t).mean())


def summarize(docs, config, random):
    metrics = {}
    power, estimated = [], []
    for d, (u, t) in zip(docs, random, strict=True):
        p = d.distribution(*config)
        for key, x in diagnostic(d, p).items():
            metrics.setdefault(key, []).append(x)
        pv, avg = ideal(d, p, u, t)
        power.append(pv)
        estimated.append(avg*len(p))
    n = sum(len(d.ids) for d in docs)
    means = {k: float(np.mean(np.concatenate(rows))) for k, rows in metrics.items()}
    result = dict(temperature=config[0], k=config[1], top_p_min_p=config[2],
                  per_token=means, observed_fisher=float(np.sum(estimated)/n))
    for k in ('entropy', 'selected_kl'):
        x = means[k]*n/len(docs)
        result[k+'_per_answer'] = x
        result[k+'_power_cap'] = {str(a): upper(a, x) for a in (.01, .001)}
        result[k+'_mean_conditional_cap'] = {
            str(a): float(np.mean([upper(a, max(0., row.sum())) for row in metrics[k]]))
            for a in (.01, .001)}
    result['quality_gate'] = bool(means['regret'] <= .4 and means['rare'] <= .08)
    result['ideal'] = {}
    for alpha in (.01, .001):
        hits = np.asarray(power) <= alpha
        result['ideal'][str(alpha)] = dict(tpr=float(hits.mean()), per_doc=hits.sum(1).tolist(),
                                              draws=N, half=[float(z.mean()) for z in np.array_split(hits, 2)])
    return result


def run(trace):
    out = dict(stats_sha256=verify(trace), seed=74118, draws_per_doc=N, families={})
    rng = np.random.default_rng(74118)
    for family in FAMILIES:
        docs = documents(trace, family)
        random = [(rng.random((N, len(d.ids))), rng.exponential(size=(N, len(d.ids)))) for d in docs]
        report = dict(visible=sum(len(d.ids) for d in docs),
                      prefix_available=int(sum(d.allowed.sum() for d in docs)), cases=[])
        for config in CONFIGS:
            result = summarize(docs, config, random)
            a = result['per_token']
            print(family, config, *[round(a[name], 4) for name in
                  ('top','entropy','selected_kl','regret','rare','kl_ref_65')],
                  result['ideal']['0.01']['tpr'], flush=True)
            report['cases'].append(result)
        out['families'][family] = report
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args.trace), indent=2, allow_nan=False)+'\n')
