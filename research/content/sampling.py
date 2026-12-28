"""Common keys and source-only decisions. All transformations happen after selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .geometry import geometry, fields, keys, projected
from .news import private
from .prepare import Cache, sources, split_text

SEEDS = (2027, 2039, 2053)
REPS = 256


def frame(strings, cache):
    texts = sorted(set(strings))
    full = np.stack([cache.encode(x) for x in texts])
    _, s, vt = np.linalg.svd(full, full_matrices=False)
    q = vt[s > 1.e-12].T
    compressed = full@q
    if np.max(np.abs(full-compressed@q.T)) > 1.e-10:
        raise ArithmeticError('loss from coordinate compression')
    return q, dict(zip(texts, compressed, strict=True))


def fixed(q, length, seed):
    g, v = keys(np.random.default_rng([49221, seed]), 1, len(q), length)
    return projected(g, v, q)


def draw(index, seed, n, extras):
    # First positions belong to fixed keys. All later ones are independent.
    controls = np.random.default_rng([49222, index, seed]).integers(n, size=1+REPS)
    removed = np.random.default_rng([49223, index, seed]).integers(extras, size=1+REPS)
    return controls, removed


def source_only(plan, ru, index, cache):
    paths = plan.summaries()
    visible = [split_text(' '.join(ru[i] for i in path)) for path in paths]
    q, lookup = frame((s for row in visible for s in row), cache)
    f = [geometry(np.stack([lookup[s] for s in row])) for row in visible]
    out = []
    for seed in SEEDS:
        p = fields(f, *fixed(q, max(map(len, visible)), seed))
        choice = np.argmin(p[:, :, 0], axis=1)
        ordinary = draw(index, seed, len(paths), len(paths[0])-len(plan.fixed))[0][0]
        out.append((choice.tolist(), int(ordinary)))
    return out


def audit(directory, vectors, output):
    cache = Cache(directory, vectors)
    items = []
    for i, (plan, texts) in enumerate(sources(directory)):
        paths = plan.summaries()
        candidate, ordinary = source_only(plan, texts['ru'], i, cache)[0]
        core = ' '.join(texts['ru'][j] for j in plan.fixed)
        for label, ix in [('C2P', candidate[0]), ('uniform', ordinary)]:
            for channel in ('ru', 'back'):
                text = ' '.join(texts[channel][j] for j in paths[ix])
                items.append((plan.document, core, text, label, channel))
    public, confidential = [], []
    for j, i in enumerate(np.random.default_rng(49226).permutation(len(items))):
        doc, core, text, label, channel = items[i]
        public.append(dict(id=j, article=doc, essential=core, text=text))
        confidential.append(dict(id=j, article=doc, method=label, channel=channel))
    path = private(output)
    for name, rows in [('review', public), ('labels', confidential)]:
        (path/(name+'.json')).write_text(json.dumps(rows, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('directory', 'vectors', 'output'):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
