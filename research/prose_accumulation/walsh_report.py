"""Aggregate C3b, keeping conditional and unconditional quantities separate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .report import counts


def collect(data, reference):
    rows = data['rows']
    n = len(rows)
    names = data['methods']
    if (data['source'] != reference['meta']['encoding']['vectors_sha256']
            or data['seeds'] != reference['seeds'] or data['reps'] != reference['reps']
            or [r['id'] for r in rows] != [r['id'] for r in reference['rows']]):
        raise ValueError('incompatible C3 comparison')
    reps = len(data['seeds'])*data['reps']
    result = {}
    for kind in ('conditional', 'mixed'):
        separate = kind == 'conditional'
        group = result[kind] = dict(n_fresh=n*reps*(2 if separate else 1), counts={})
        for alpha in data['alphas']:
            cell = group['counts'][str(alpha)] = {}
            for event in ('marked', 'null'):
                hits = counts(data, kind, event, alpha)
                counted = cell[event] = {}
                if separate:
                    counted['by_model'] = hits.sum(axis=(0, -1)).tolist()
                    hits = hits.sum(axis=2)
                else:
                    counted['fixed'] = counts(data, kind, event, alpha, 'fixed').sum(axis=0).tolist()
                counted['series'] = hits.sum(axis=0).tolist()
                counted['total'] = hits.sum(axis=(0, -1)).tolist()
    sample = np.random.default_rng(57313).integers(n, size=(20000, n))
    hits = counts(data, 'conditional', 'marked', .01).sum(axis=(2, -1))/(2.*reps)
    base = counts(reference, 'conditional', 'marked', .01).sum(axis=(2, -1))/(2.*reps)
    delta = hits[:, :, 1]-base[:, [0], 1]
    low = np.quantile(delta[sample].mean(axis=1), .05/len(names), axis=0)
    mixture = counts(data, 'mixed', 'marked', .01).sum(axis=-1)/(1.*reps)
    control = [np.array(x['counts']['0.01']['null']['total'])/x['n_fresh'] for x in result.values()]
    stats, decision = {}, []
    for k, name in enumerate(names):
        x = [r['stats'][name] for r in rows]
        channels = [r['channel'] for r in x]
        en = {field: float(np.mean([row[0]['en_mean'][field] for row in channels]))
              for field in channels[0][0]['en_mean']}
        means = {field: np.mean([[unit[field] for unit in row] for row in channels], axis=0).tolist()
                 for field in ('transfer', 'maximum', 'conditional', 'conditional_max')}
        for field in ('posterior', 'average'):
            means[field] = np.mean([[unit['observed'][field] for unit in row] for row in channels],
                                   axis=0).tolist()
        mean_hits = hits[:, k].mean(axis=0)
        diff = delta[:, k].mean()
        rules = dict(real=bool(np.all(mean_hits >= [.075, .04, .03])), gain=bool(diff >= .015),
                     low=bool(low[k] > 0.), simulated=bool(mixture[:, k, 1].mean() >= .03),
                     null=bool(max(c[k].max() for c in control) <= .017))
        stats[name] = dict(clean=en, means=means, min_rank=min(r['rank'] for r in x),
                           median_ms=float(1000*np.median([r['prepare_s'] for r in x])),
                           delta=float(diff), simultaneous_lower=float(low[k]),
                           better=int(np.sum(delta[:, k] > 0)), rules=rules)
        if all(rules.values()):
            decision.append(name)
    best = None
    if 'Span' in decision:
        gap = stats['Span']['delta']-stats['Fast']['delta']
        best = 'Fast' if 'Fast' in decision and gap <= .005 else 'Span'
    elif decision:
        best = max(decision, key=lambda x: stats[x]['delta'])
    return dict(n_prompts=n, methods=names, channels=data['views'], counts=result, diagnostics=stats,
                raw_oracles=np.mean([r['raw_assignment'] for r in rows], axis=(0, 1)).tolist(),
                max_error=max(r['agreement'] for r in rows), cpu_s=sum(r['cpu_s'] for r in rows),
                fast_error=float(np.mean([r['fast_squared_error'] for r in rows])),
                calls=[sum(r[key] for r in rows) for key in ('full_calls', 'fast_calls')],
                proceed=best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = collect(json.loads(args.input.read_text()), json.loads(args.reference.read_text()))
    print('decision', result['proceed'], 'counts', result['calls'], result['fast_error'])
    for k, name in enumerate(result['methods']):
        v = result['diagnostics'][name]
        print(name, 'delta', round(100*v['delta'], 3), 'lower',
              round(100*v['simultaneous_lower'], 3), 'better', v['better'], v['rules'])
        for group in result['counts'].values():
            cell = group['counts']['0.01']
            print(cell['marked']['total'][k], cell['null']['total'][k])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
