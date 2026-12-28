"""C3. Strictly separate conditional endpoints, whole-answer selection and mixtures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .corpus import answers, population
from .design import ALPHAS, REPS, SEEDS, controls, tables
from .fields import (
    CORE, COUNTER, EPS, bound, conditional, directions, feature, fold, moments,
    overlaps, paired_mean, projection_norms, projections, pvalue, scalar_reader,
    second_moment,
)
from .mixed import plans, simulate
from .prepare import Cache, MODES, VIEWS, observed


def posterior(y, d, g, whole):
    # Axes are method, source, channel, key. First key is the common fixed table.
    shape = (len(CORE), 2, len(MODES), len(g))
    clean, marked, score = [np.empty(shape) for _ in range(3)]
    means, variances = [np.empty(shape[:-1]) for _ in range(2)]
    best = np.empty((len(CORE), len(MODES)))
    z = {h: projections(g, d, h) for h in (True, False)}
    error = 0.
    for k, name in enumerate(CORE):
        spectral = name.startswith('C3')
        for j in range(len(MODES)):
            v = [feature(row[j], name) for row in y]
            best[k, j] = paired_mean(*v, d, spectral)
            for i, reader in enumerate(v):
                s = 1.-2.*i
                b = overlaps(reader, d, spectral)
                if np.linalg.norm(reader) < EPS:
                    means[k, i, j] = variances[k, i, j] = 0.
                else:
                    means[k, i, j], variances[k, i, j] = moments(s*b)
                chosen, base = conditional(g, z[spectral], reader, b, s)
                score[k, i, j] = chosen
                marked[k, i, j] = pvalue(chosen, reader)
                clean[k, i, j] = pvalue(base, reader)
                # Compare one fresh key to an explicit draw on the conditional support.
                direct = scalar_reader(y[i][j], fold(g[1], d, s, spectral), name)
                error = max(error, abs(direct-marked[k, i, j, 1]))
            if means[k, :, j].mean() > best[k, j]+1.e-11:
                raise ArithmeticError('paired oracle violated')
    if error > 1.e-9:
        raise ArithmeticError('posterior replay failed')
    # Whole-answer selection uses the unreflected table on both original answers.
    source = clean[:, :, 0].argmin(axis=1)
    whole_mark = np.take_along_axis(clean, source[:, None, None, :], axis=1)[:, 0]
    whole_null = np.take_along_axis(clean, whole[None, None, None, :], axis=1)[:, 0]
    return (marked, clean), (whole_mark, whole_null), score, means, variances, best, error


def record(arrays, fixed):
    # Input per seed ends with common key followed by REPS fresh keys.
    result = {}
    for kind, sequence in zip(('marked', 'null'), zip(*arrays, strict=True), strict=True):
        values = np.stack(sequence, axis=-2)
        if not np.all(np.isfinite(values)) or np.min(values) < 0. or np.max(values) > 1.:
            raise ValueError('invalid p-value')
        stats = result[kind] = {}
        for alpha in ALPHAS:
            hits = values <= alpha
            stat = stats[str(alpha)] = dict(fresh=hits[..., 1:].sum(axis=-1).tolist())
            if fixed:
                stat['fixed'] = hits[..., 0].astype(int).tolist()
    return result


def oracle(d, y):
    result = []
    for row in y:
        record = []
        for x in row:
            r = projection_norms(d, x)
            rank = np.linalg.matrix_rank(x) if len(x) else 0
            record.append(dict(rank=int(rank), dim=len(x), m2=second_moment(r),
                               r2=float(np.sum(r*r)), r_max=float(r.max()),
                               limit=[bound(r, a) for a in ALPHAS]))
        result.append(record)
    return result


def prompt(index, pair, cache):
    t = time.process_time()
    info = cache.meta['prompts'][str(index)]
    if any(v['changed'] for v in info['parser'].values()):
        raise ValueError('need to explicitly reparse mixed paths')
    x = cache.candidates(pair)
    d = directions(x)
    y = [[cache.encode(observed(a, view)) for view in MODES] for a in pair]
    conditional_rows, whole_rows, mixed_rows, balanced = [], [], [], []
    scores = []
    error = 0.
    seconds = dict(posterior=0., plans=0., mixed=0.)
    for seed in SEEDS:
        g = tables(index, seed, info['max_rows'])
        ordinary, whole, coins = controls(index, seed, len(d))
        start = time.process_time()
        c, w, score, means, var, best, delta = posterior(y, d, g, whole)
        seconds['posterior'] += time.process_time()-start
        scores.append(score[..., 1:])
        conditional_rows.append(c)
        whole_rows.append(w)
        start = time.process_time()
        chosen = plans(x, d, g, coins)
        seconds['plans'] += time.process_time()-start
        balanced.append(chosen['C3S'][1:].sum(axis=0).tolist())
        start = time.process_time()
        pos, nul, gap = simulate(cache, pair, g, chosen, ordinary)
        seconds['mixed'] += time.process_time()-start
        mixed_rows.append((pos, nul))
        error = max(error, delta, gap)
    values = np.concatenate(scores, axis=-1)
    stats = dict(expected=means.tolist(), observed=values.mean(axis=-1).tolist(),
                 variance=var.tolist(), empirical=values.var(axis=-1, ddof=1).tolist(),
                 upper_mean=best.tolist(), span=oracle(d, y))
    return dict(id=index, length=len(x), active=int((np.linalg.norm(d, axis=1) > EPS).sum()),
                alternatives_cos=float(np.mean(np.sum(x[:, 0]*x[:, 1], axis=1))),
                balance=balanced, timings=seconds, max_error=error, moments=stats,
                conditional=record(conditional_rows, False), whole=record(whole_rows, True),
                mixed=record(mixed_rows, True), cpu_s=time.process_time()-t)


def run(root, directory):
    cache = Cache(directory)
    if cache.meta['population'] != population(root):
        raise ValueError('changed cohort')
    rows = []
    for i, pair in answers(root):
        rows.append(prompt(i, pair, cache))
        print(i, 'n', rows[-1]['length'], 'check', '%.1e' % rows[-1]['max_error'],
              'cpu_s', round(rows[-1]['cpu_s'], 2), flush=True)
    return dict(protocol='6e7f072', seeds=SEEDS, reps=REPS, alphas=ALPHAS, meta=cache.meta,
                methods=CORE, additional=COUNTER, modes=MODES, mixed_views=VIEWS, rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'directory', 'out'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args.root, args.directory),
                                   separators=(',', ':'), allow_nan=False)+'\n')
