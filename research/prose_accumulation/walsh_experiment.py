"""C3b. Order-agnostic sender selection and tests on existing SEFD vectors only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtr

from .corpus import answers, population, spans
from .design import ALPHAS, REPS, SEEDS, controls
from .experiment import record
from .fields import C, EPS, directions
from .prepare import Cache, VIEWS
from .walsh import (
    MATRIX, NAMES, Corpus, alignment, components, convert, cube, design,
    feature_batch, first, frame, pack, polar,
)


def corpus_for(pair, view, cache):
    mapping = spans(pair, view)
    if max(len(items) for options in mapping for items in options) > 1:
        raise ValueError('this pilot expects at most one observed sentence per slot')
    units = sorted({s for row in mapping for source in row for s in source})
    indices = {s: i for i, s in enumerate(units)}
    slots = np.array([[indices[row[0]] if row else -1 for row in slot] for slot in mapping])
    return Corpus.from_rows(cache.encode(units), slots)


def full(seed, m, d=384):
    rng = np.random.default_rng([57311, seed])
    return rng.normal(size=(d, d)), rng.normal(size=d), rng.normal(size=m)


def keys(index, views):
    """Same full-space joint key law across all observations of a prompt."""
    source = views[0]
    m, d = len(source.slots), len(source.basis)
    common = frame(np.vstack([v.basis.T for v in views]))
    k = common.shape[1]
    result = []
    for seed in SEEDS:
        matrix, vector, extra = full(seed, m, d)
        rng = np.random.default_rng([57310, index, seed])
        g, u = rng.normal(size=(REPS, k, k)), rng.normal(size=(REPS, k))
        h = np.vstack((extra, rng.normal(size=(REPS, m))))
        control = pack(1-2*controls(index, seed, m)[0])
        local = []
        for view in views:
            q = view.basis
            cross = common.T@q
            mat = np.vstack(((q.T@matrix@q).ravel(), (cross.T@g@cross).reshape(REPS, -1)))
            vec = np.vstack((vector@q, u@cross))
            local.append((mat, vec))
        result.append((local, h, control))
    return result


def direct_check(code, source, view, name, signs, seed, predicted_z, predicted_t):
    matrix, vector, extra = full(seed, len(signs), len(view.basis))
    g = matrix.ravel() if name in MATRIX else vector
    y = view.original(signs)
    f = feature_batch(y[None], name)[0]
    lifted = convert(code.reader, source.basis.T, name in MATRIX)
    direct = lifted@g+code.extra@extra
    err = max(abs(f@g-predicted_t), np.max(np.abs(direct-predicted_z)))
    if err > 1.e-8 or not np.array_equal(direct < 0, signs < 0):
        raise ArithmeticError('blind/direct coordinate comparison failed')
    return float(err)


def measure(name, source, view, j, signs, code, z, g, control, f, seed):
    matrix = name in MATRIX
    selected = pack(z)
    v = f[selected]
    score = np.einsum('ij,ij->i', v, g)
    null = np.einsum('ij,ij->i', f[control], g)
    p = np.where(np.sum(v*v, axis=1) > EPS, ndtr(-score), 1.)
    p0 = np.where(np.sum(f[control]**2, axis=1) > EPS, ndtr(-null), 1.)
    error = direct_check(code, source, view, name, signs[selected[0]], seed, z[0], score[0])
    # Compute both conditional endpoints by substituting the folded coordinates.
    endpoints = f[[0, -1]]
    b = convert(endpoints, view.basis.T@source.basis, matrix)@code.reader.T
    valid = np.sum(endpoints**2, axis=1, keepdims=True) > EPS
    t0 = endpoints@g.T
    t1 = t0+(b*np.array([[1.], [-1.]]))@np.abs(z).T-b@z.T
    p_mark = np.where(valid, ndtr(-t1), 1.)
    p_base = np.where(valid, ndtr(-t0), 1.)
    info = dict(average=float(np.mean(score[1:])), posterior=float(np.mean(t1[:, 1:])))
    return p, p0, p_mark, p_base, info, error


def channel_summary(name, source, view, signs, code, f):
    l = first(signs, f)
    current = convert(code.reader, source.basis.T@view.basis, name in MATRIX)
    checks = components(signs, f, l, code) if source is view else {}
    endpoint = (f[0]-f[-1])*.5
    actual = float(C*np.sum(current*endpoint))
    oracle = float(C*np.sqrt(len(l))*np.linalg.norm(endpoint))
    transferred = float(C*np.sum(l*current))
    optimum = float(C*np.linalg.svd(l, compute_uv=False).sum())
    if not (actual <= oracle+1.e-8 and transferred <= optimum+1.e-8):
        raise ArithmeticError('mean exceeds transmission envelope')
    return dict(en_mean=checks, transfer=transferred, maximum=optimum,
                conditional=actual, conditional_max=oracle,
                refusals=int(np.sum(np.sum(f*f, axis=1) < EPS)))


def prompt(index, pair, cache):
    begin = time.process_time()
    if any(v['changed'] for v in cache.meta['prompts'][str(index)]['parser'].values()):
        raise ValueError('mixed pre-parsing mismatch')
    views = [corpus_for(pair, view, cache) for view in VIEWS]
    source = views[0]
    m = len(source.slots)
    d = directions(cache.candidates(pair))
    align = [[alignment(d, cache.encode(getattr(answer, mode)), 1.-2.*i)
              for mode in VIEWS] for i, answer in enumerate(pair)]
    streams = keys(index, views)
    t = time.process_time()
    # Fast paths and their features are formed before any enumeration.
    fast_signs = design(m, np.random.default_rng([57312, index]), 2)
    fast_l = first(fast_signs, source.features(fast_signs, 'Fast'))
    fast_code = polar(fast_l)
    fast_cpu = time.process_time()-t
    signs = cube(m)
    stats = {}
    shape = (len(SEEDS), len(NAMES), len(VIEWS), REPS+1)
    mix, control = np.empty(shape), np.empty(shape)
    cond, base = np.empty((*shape[:2], 2, *shape[2:])), np.empty((*shape[:2], 2, *shape[2:]))
    error = 0.
    for k, name in enumerate(NAMES):
        t = time.process_time()
        if name == 'Fast':
            code = fast_code
            sender = fast_cpu
        else:
            f0 = source.features(signs, name)
            l = first(signs, f0)
            code = polar(l)
            sender = time.process_time()-t
        if name == 'Span':
            fast_err = float(np.sum((l-fast_l)**2))
        slot = 0 if name in MATRIX else 1
        z = []
        for streams_j, h, _ in streams:
            z.append(code.scores(streams_j[0][slot], h))
        channel = []
        for j, view in enumerate(views):
            f = f0 if j == 0 and name != 'Fast' else view.features(signs, name)
            row = channel_summary(name, source, view, signs, code, f)
            observed = []
            for h, ((g, _, ordinary), seed) in enumerate(zip(streams, SEEDS, strict=True)):
                result = measure(name, source, view, j, signs, code, z[h], g[j][slot],
                                 ordinary, f, seed)
                m1, m0, c1, c0, averages, err = result
                observed.append(averages)
                error = max(error, err)
                mix[h, k, j], control[h, k, j] = m1, m0
                cond[h, k, :, j], base[h, k, :, j] = c1, c0
            row['observed'] = {key: float(np.mean([r[key] for r in observed]))
                               for key in ('average', 'posterior')}
            channel.append(row)
        stats[name] = dict(rank=code.rank, prepare_s=sender, channel=channel)
        if name != 'Fast':
            del f0
        del f
    return dict(id=index, length=m, agreement=error, stats=stats, raw_assignment=align,
                fast_squared_error=fast_err, fast_calls=len(fast_signs), full_calls=len(signs),
                conditional=record(list(zip(cond, base, strict=True)), False),
                mixed=record(list(zip(mix, control, strict=True)), True),
                cpu_s=time.process_time()-begin)


def run(root, directory):
    cache = Cache(directory)
    if cache.meta['population'] != population(root):
        raise ValueError('source cohort changed')
    start = time.process_time()
    rows = []
    for i, pair in answers(root):
        rows.append(prompt(i, pair, cache))
        print(i, 'check', '%.1e' % rows[-1]['agreement'], 'cpu_s',
              round(rows[-1]['cpu_s'], 2), flush=True)
        if time.process_time()-start > 575.:
            raise TimeoutError('fixed budget exhausted')
    return dict(protocol='8202095', source=cache.meta['encoding']['vectors_sha256'],
                seeds=SEEDS, reps=REPS, alphas=ALPHAS, methods=NAMES, views=VIEWS, rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'directory', 'out'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args.root, args.directory),
                                   separators=(',', ':'), allow_nan=False)+'\n')
