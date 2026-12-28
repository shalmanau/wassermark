"""Form a second independent blind review and summarize both sets of grades."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtr

from .geometry import EPS, split_text, unit
from .news import private, write_json
from .oscillation import weights
from .prepare import Cache, sources


def choice(x, g, w):
    if len(x) < 2:
        return 1., 1.
    h = x-x.mean(0)
    _, s, vt = np.linalg.svd(h, full_matrices=False)
    rank = int(np.sum(s>EPS))
    b = vt[:rank]
    z = np.sum((b@g)*b)/np.sqrt(rank) if rank else 0.
    oscillatory = weights(len(x))[0]@x
    return (float(ndtr(-z)) if rank else 1.,
            float(ndtr(-unit(oscillatory)@w)) if np.linalg.norm(oscillatory)>EPS else 1.)


def second(directory, vectors, output):
    cache = Cache(directory, vectors)
    items, search, scoring = [], [], []
    rng = np.random.default_rng([49221, 2027])
    g, v = rng.normal(size=(384, 384)), rng.normal(size=384)
    checks = []
    for i, (plan, texts) in enumerate(sources(directory)):
        paths = plan.summaries()
        ru = [' '.join(texts['ru'][j] for j in path) for path in paths]
        ti = time.process_time_ns()
        x = [np.stack([cache.encode(s) for s in split_text(text)]) for text in ru]
        p = np.array([choice(r, g, v) for r in x])
        marked = int(np.argmin(p[:, 1]))
        checks.append(bool(p[marked, 1] <= .01))
        search.append((time.process_time_ns()-ti)/1.e6)
        ti = time.process_time_ns()
        for _ in range(10):
            choice(np.stack([cache.encode(s) for s in split_text(ru[marked])]), g, v)
        scoring.append((time.process_time_ns()-ti)/1.e7)
        ordinary = int(np.random.default_rng([49227, i]).integers(len(paths)))
        core = ' '.join(texts['ru'][j] for j in plan.fixed)
        for label, ix in [('DCT', marked), ('uniform', ordinary)]:
            items.append((plan.document, core, ru[ix], label))
    public, confidential = [], []
    for j, i in enumerate(np.random.default_rng(49228).permutation(len(items))):
        doc, core, text, label = items[i]
        public.append(dict(id=j, article=doc, essential=core, text=text))
        confidential.append(dict(id=j, article=doc, method=label, channel='ru'))
    path = private(output)
    for name, rows in [('review', public), ('labels', confidential),
                       ('timing', dict(search_ms=search, read_ms=scoring, direct_hits_2027=checks))]:
        write_json(path/(name+'.json'), rows)


def audit(directory):
    labels = json.loads((directory/'labels.json').read_text())
    grades = json.loads((directory/'grades.json').read_text())
    if sorted(x['id'] for x in grades) != list(range(len(labels))):
        raise ValueError('incomplete review')
    stats = {}
    for score in sorted(grades, key=lambda x: x['id']):
        label = labels[score['id']]
        if score['id'] != label['id']:
            raise ValueError('inconsistent labels')
        result = stats.setdefault(label['method']+'_'+label['channel'], [])
        flags = [score[k] for k in ('core', 'coherent', 'error')]
        if any(type(x) is not bool for x in flags):
            raise ValueError('boolean scores only')
        result.append(dict(id=score['id'], article=label['article'], core=flags[0],
                           coherent=flags[1], error=flags[2], ok=flags[0] and flags[1] and not flags[2]))
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--vectors', type=Path)
    p.add_argument('--second', type=Path)
    p.add_argument('--summary', type=Path)
    args = p.parse_args()
    if args.summary:
        write_json(args.summary, audit(args.directory))
    else:
        second(args.directory, args.vectors, args.second)
