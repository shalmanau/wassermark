"""C2. Paired search over editorial choices, blinded reading and joint oracle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtri

from .geometry import METHODS, blind, fields, geometry, incidence, keys
from .news import inventory, write_json
from .prepare import Cache, VERSIONS, sources, variants
from .sampling import REPS, SEEDS, draw, fixed, frame, source_only

ALPHAS = (.01, .001)
VIEWS = (*VERSIONS, *(v+'_id' for v in VERSIONS), 'delete', 'joint_mt', 'joint_all')
SLEPIAN_DRAWS = 50_000


def laws(index, q, length, n, extras):
    gs, vs, ordinary, omitted = [], [], [], []
    for seed in SEEDS:
        a, b = fixed(q, length, seed)
        g, v = keys(np.random.default_rng([49220, index, seed]), REPS, q.shape[1], length)
        gs.extend([a, g])
        vs.extend([b, v])
        null, erase = draw(index, seed, n, extras)
        ordinary.append(null)
        omitted.append(erase)
    return tuple(np.concatenate(t, axis=0) for t in (gs, vs, ordinary, omitted))


def facts(index, paths, features):
    if any(f.rank != len(path)-1 for f, path in zip(features, paths, strict=True)):
        raise ArithmeticError('the precise rank condition for fact comparison failed')
    weights = incidence(paths)
    gram = weights@weights.T
    normal = np.stack([f.p.ravel() for f in features])
    dots = normal@normal.T
    gap = float(np.min(dots-gram))
    if gap < -1.e-9 or np.max(np.abs(np.diag(dots)-1.)) > 1.e-9:
        raise ArithmeticError('comparison condition violated')
    rng = np.random.default_rng([49225, index])
    thresholds = -ndtri(np.array(ALPHAS))
    count = np.zeros(len(ALPHAS), dtype=int)
    for _ in range(SLEPIAN_DRAWS//1000):
        v = (rng.normal(size=(1000, weights.shape[1]))@weights.T).max(axis=1)
        count += (v[:, None] >= thresholds[None, :]).sum(axis=0)
    active = np.triu_indices(len(paths), 1)
    return dict(bound_count=count.tolist(), minimum_gap=gap,
                mean_corr=float(dots[active].mean()), average_floor=float(gram[active].mean()))


def stats(observed, x):
    lengths = [len(t) for t in observed]
    return dict(rank_min=min(t.rank for t in x), rank_max=max(t.rank for t in x),
                singular_min=min(t.smallest for t in x),
                deficient=sum(t.rank != n-1 for t, n in zip(x, lengths, strict=True)),
                n=len(lengths))


def aggregate(a):
    # Input methods x views x (seeds * (1 fixed + repetitions)) of p-values.
    z = a.reshape(*a.shape[:-1], len(SEEDS), REPS+1)
    if not np.all(np.isfinite(z)) or np.min(z) < 0 or np.max(z) > 1:
        raise ValueError('bad p-values')
    return {str(alpha): dict(fixed=(z[..., 0] <= alpha).astype(int).tolist(),
                             fresh=(z[..., 1:] <= alpha).sum(axis=-1).tolist())
            for alpha in ALPHAS}


def document(plan, texts, index, cache):
    start = time.process_time()
    paths = plan.summaries()
    n = len(paths)
    options = dict(variants(plan, texts))
    extras = len(paths[0])-len(plan.fixed)
    q, lookup = frame((s for rows in options.values() for row in rows for s in row), cache)
    length = max(len(row) for values in options.values() for row in values)
    g, v, ordinary, omitted = laws(index, q, length, n, extras)
    hashes = source_only(plan, texts['ru'], index, cache)
    elapsed_keys = time.process_time()-start
    # Candidate rows can change count after a transformation. No requirement
    # that the reader should recover all sentence boundaries exactly.
    p, coordinates, ranks, costs = {}, {}, {}, {}
    selected = None
    direct_error = 0.
    for view, rows in options.items():
        tic = time.process_time()
        local = [geometry(np.stack([lookup[s] for s in row])) for row in rows]
        ranks[view] = stats(rows, local)
        coordinates[view] = np.stack([f.p.ravel() for f in local])
        if view == 'ru_id':
            comparison = facts(index, paths, local)
        scores = fields(local, g, v)
        costs[view] = time.process_time()-tic
        if view == 'ru':
            selected = np.argmin(scores, axis=1)
            for i, (chosen, base) in enumerate(hashes):
                j = i*(1+REPS)
                if selected[:, j].tolist() != chosen or ordinary[j] != base:
                    raise ArithmeticError('selection is not identical to the RU-only calculation')
        if view == 'delete':
            cut = np.arange(n)[:, None]*extras+omitted[None, :]
            scores = np.take_along_axis(scores, cut[None, :, :], axis=1)
        if view in VERSIONS:
            # One selected, whole, canonical string per version. No other inputs.
            ix = selected[0, 0]
            text = ' '.join(texts[view][j] for j in paths[ix])
            check = blind(text, cache, SEEDS[0])
            actual = np.array([check[k] for k in METHODS])
            direct_error = max(direct_error, float(np.max(np.abs(actual-scores[:, ix, 0]))))
        p[view] = scores
    if direct_error > 1.e-9:
        raise ArithmeticError('blind vs compressed disagreement')
    p['joint_mt'] = np.maximum(p['ru'], p['mt'])
    p['joint_all'] = np.maximum(p['joint_mt'], p['back'])
    overlap = {}
    for view in VIEWS[:-2]:
        if view in ('ru', 'ru_id'):
            continue
        base = 'ru_id' if view.endswith('_id') else 'ru'
        a = coordinates[base]
        if view == 'delete':
            a = np.repeat(a, extras, axis=0)
        rho = np.einsum('ij,ij->i', a, coordinates[view])
        overlap[view] = dict(mean=float(rho.mean()), minimum=float(rho.min()),
                             q10=float(np.quantile(rho, .1)))
    clean = {view: sum(row == truth for row, truth in
                       zip(options[view], options[view+'_id'], strict=True)) for view in VERSIONS}
    lengths = np.array([len(' '.join(t).split()) for t in options['ru']])
    success, null, oracle = [], [], []
    for view in VIEWS:
        z = p[view]
        success.append(np.take_along_axis(z, selected[:, None, :], axis=1)[:, 0])
        null.append(z[:, ordinary, np.arange(len(ordinary))])
        oracle.append(z.min(axis=1))
    outcome = np.stack(success, axis=1)
    if np.any(np.stack(oracle, axis=1) > outcome+1.e-14):
        raise ArithmeticError('violation of oracle bound')
    return dict(index=index, name=plan.name, dimension=q.shape[1],
                comparison=comparison, overlap=overlap, ranks=ranks, exact_segmentation=clean,
                words=dict(uniform=float(lengths.mean()),
                           selected=lengths[selected].mean(axis=-1).tolist()),
                direct_max_error=direct_error, keys_cpu_s=elapsed_keys, scoring_cpu_s=costs,
                marked=aggregate(outcome), null=aggregate(np.stack(null, axis=1)),
                oracle=aggregate(np.stack(oracle, axis=1)), cpu_s=time.process_time()-start)


def run(directory, vectors):
    cache = Cache(directory, vectors)
    back = json.loads((directory/'back.json').read_text())
    back.pop('outputs')
    rows = []
    for index, (plan, texts) in enumerate(sources(directory)):
        row = document(plan, texts, index, cache)
        print(plan.name, 'd', row['dimension'], 'CPU s', round(row['cpu_s'], 2), flush=True)
        rows.append(row)
    return dict(reps=REPS, seeds=SEEDS, views=VIEWS, methods=METHODS, alphas=ALPHAS,
                bound_draws=SLEPIAN_DRAWS, inputs=inventory(), encoding=cache.info,
                back=back, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('directory', 'vectors', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_json(args.output, run(args.directory, args.vectors))
