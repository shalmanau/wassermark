"""C2b. Positional DCT modes on the identical frozen C2 texts and vector keys."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtr

from .experiment import VIEWS, aggregate, laws
from .geometry import EPS, unit
from .prepare import Cache, sources, variants
from .sampling import frame

SPECTRAL = ('DCT', 'alternating', 'slow', 'SF1', 'Raw')


def weights(m):
    i = np.arange(m)
    return np.stack(((-1.)**i*np.sin(np.pi*(i+.5)/m), (-1.)**i,
                     np.cos(np.pi*(i+.5)/m), np.ones(m)))


def proof():
    errors = []
    for m in range(2, 65):
        c = unit(weights(m)[0])
        difference = np.diff(np.eye(m), axis=0)
        laplacian = difference.T@difference
        maximum = float(np.linalg.eigvalsh(laplacian)[-1])
        errors.extend([abs(c@laplacian@c-maximum), abs(c.sum()),
                       abs(maximum-2.-2.*np.cos(np.pi/m))])
    if max(errors) > 1.e-12:
        raise ArithmeticError('DCT maximization check')
    return float(max(errors))


def scores(rows, lookup, v):
    combined = []
    raw = np.zeros((len(rows), *v.shape[1:]))
    for i, row in enumerate(rows):
        x = np.stack([lookup[s] for s in row])
        raw[i, :len(x)] = unit(x)
        combined.append(np.stack([unit(z) if np.linalg.norm(z)>EPS else np.zeros_like(z)
                                  for z in weights(len(x))@x]))
    features = np.stack(combined, axis=1)
    probabilities = ndtr(-(features@v[:, 0].T))
    probabilities[np.linalg.norm(features, axis=2) < 1.-1.e-7] = 1.
    position = ndtr(-(raw.reshape(len(rows), -1)@v.reshape(len(v), -1).T))
    p = np.concatenate((probabilities, position[None]), axis=0)
    p[:, np.array([len(row) for row in rows]) < 2] = 1.
    return p, features[0]


def document(plan, texts, index, cache, original):
    paths = plan.summaries()
    n = len(paths)
    extras = len(paths[0])-len(plan.fixed)
    options = dict(variants(plan, texts))
    q, lookup = frame((s for rows in options.values() for row in rows for s in row), cache)
    length = max(len(row) for values in options.values() for row in values)
    _, v, ordinary, omitted = laws(index, q, length, n, extras)
    p, vectors = {}, {}
    for view, rows in options.items():
        x, y = scores(rows, lookup, v)
        if view == 'delete':
            cut = np.arange(n)[:, None]*extras+omitted[None, :]
            x = np.take_along_axis(x, cut[None, :, :], axis=1)
        p[view] = x
        vectors[view] = y
    p['joint_mt'] = np.maximum(p['ru'], p['mt'])
    p['joint_all'] = np.maximum(p['joint_mt'], p['back'])
    selected = np.argmin(p['ru'], axis=1)
    success, null, oracle = [], [], []
    for view in VIEWS:
        z = p[view]
        success.append(np.take_along_axis(z, selected[:, None, :], axis=1)[:, 0])
        null.append(z[:, ordinary, np.arange(len(ordinary))])
        oracle.append(z.min(axis=1))
    inner = (vectors['ru']@vectors['ru'].T)[np.triu_indices(n, 1)]
    overlap = {}
    for view in ('mt', 'ref', 'back', 'delete'):
        base = np.repeat(vectors['ru'], extras, axis=0) if view == 'delete' else vectors['ru']
        rho = np.einsum('ij,ij->i', base, vectors[view])
        overlap[view] = dict(mean=float(rho.mean()), minimum=float(rho.min()))
    item = dict(index=index, name=plan.name, dimension=q.shape[1], overlap=overlap,
                negative_pairs=int((inner < 0.).sum()), pairs=len(inner),
                mean_corr=float(inner.mean()), minimum_corr=float(inner.min()),
                marked=aggregate(np.stack(success, axis=1)),
                null=aggregate(np.stack(null, axis=1)), oracle=aggregate(np.stack(oracle, axis=1)))
    if item['name'] != original['name']:
        raise ValueError('article mismatch')
    for kind in ('marked', 'null', 'oracle'):
        for threshold, values in item[kind].items():
            for keys, counts in values.items():
                if counts[3:5] != original[kind][threshold][keys][3:5]:
                    raise ArithmeticError('SF1 or Raw replication failed')
    return item


def run(directory, vectors, prior):
    t = time.process_time()
    error = proof()
    ref = json.loads(prior.read_text())
    cache = Cache(directory, vectors)
    if any(cache.info[k] != ref['encoding'][k] for k in ('revision', 'item_sha256', 'vectors_sha256')):
        raise ValueError('changed encoder inputs')
    rows = []
    for i, (plan, texts) in enumerate(sources(directory)):
        rows.append(document(plan, texts, i, cache, ref['rows'][i]))
    return dict(extremum_error=error, methods=SPECTRAL, views=VIEWS, rows=rows,
                cpu_s=time.process_time()-t)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('directory', 'vectors', 'prior', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.directory, args.vectors, args.prior),
                                      allow_nan=False, separators=(',', ':'))+'\n')
