"""Aggregate prespecified C2 and C2b tests. Inputs contain counts, no candidate text."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def merged(a, b, level, kind, seeds):
    def read(raw):
        return np.array([r[kind][str(level)][seeds] for r in raw['rows']])
    x, y = read(a), read(b)
    if not np.array_equal(x[:, 3:5], y[:, 3:5]):
        raise ValueError('incompatible controls')
    return np.concatenate([x, y[:, :3]], axis=1)


def collect(a, b):
    views = a['views']
    names = a['methods']+b['methods'][:3]
    counts = {}
    n = len(a['rows'])
    size = a['reps']*len(a['seeds'])
    for alpha in a['alphas']:
        cell = counts[str(alpha)] = {}
        for kind in ('marked', 'null', 'oracle'):
            fresh = merged(a, b, alpha, kind, 'fresh')
            fixed = merged(a, b, alpha, kind, 'fixed')
            cell[kind] = dict(totals=fresh.sum(axis=(0, 3)).tolist(),
                              fixed=fixed.sum(axis=0).tolist(),
                              series=fresh.sum(axis=0).tolist())
    rng = np.random.default_rng(49224)
    sample = rng.integers(n, size=(5000, n))
    mark = merged(a, b, .01, 'marked', 'fresh').sum(axis=3)/size
    comparisons = {}
    for method, allowed in [('C2P', np.arange(1, 6)), ('DCT', np.arange(6))]:
        outcome = comparisons[method] = {}
        idx = names.index(method)
        for channel in views:
            hits = mark[:, :, views.index(channel)]
            mean = hits.mean(axis=0)
            control = allowed[mean[allowed].argmax()]
            boot = hits[sample].mean(axis=1)
            draws = boot[:, idx]-boot[:, allowed].max(axis=1)
            outcome[channel] = dict(control=names[control], delta=float(mean[idx]-mean[control]),
                                    lo_hi=np.quantile(draws, [.025, .975]).tolist(),
                                    better=int((hits[:, idx] > hits[:, control]).sum()))
    return dict(n_fresh=size*n, n_fixed=n, views=views, methods=names,
                counts=counts, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scores', 'oscillation', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = collect(json.loads(args.scores.read_text()), json.loads(args.oscillation.read_text()))
    for method, m in enumerate(result['methods']):
        print(m)
        for level, cell in result['counts'].items():
            print(level, ' '.join(f'{x}/{y}' for x, y in zip(cell['marked']['totals'][method],
                   cell['null']['totals'][method], strict=True)))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
