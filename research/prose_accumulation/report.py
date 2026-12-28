"""Recompute C3 tables and paired intervals without any model or corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def counts(data, kind, event, alpha, mode='fresh'):
    return np.array([r[kind][event][str(alpha)][mode] for r in data['rows']])


def compare(matrix, names, controls, sample):
    # matrix axes: prompt, method, channel. Resample whole prompts only.
    averages = matrix.mean(axis=0)
    draws = matrix[sample].mean(axis=1)
    out = []
    eligible = [names.index(k) for k in controls]
    for j in range(averages.shape[1]):
        k = eligible[averages[eligible, j].argmax()]
        delta = draws[:, 0, j]-draws[:, eligible, j].max(axis=1)
        out.append(dict(control=names[k], delta=float(averages[0, j]-averages[k, j]),
                        lo_hi=np.quantile(delta, [.025, .975]).tolist(),
                        wins=int(np.sum(matrix[:, 0, j] > matrix[:, k, j]))))
    return out


def collect(data, reviews):
    rows = data['rows']
    n = len(rows)
    sample = np.random.default_rng(57303).integers(n, size=(5000, n))
    reps = data['reps']*len(data['seeds'])
    outputs = {}
    for kind in ('conditional', 'whole', 'mixed'):
        separate = kind == 'conditional'
        per_prompt = 2 if separate else 1
        names = data['methods']+(data['additional'] if kind == 'mixed' else [])
        modes = data['mixed_views'] if kind == 'mixed' else data['modes']
        ag = outputs[kind] = dict(n_fresh=n*per_prompt*reps, methods=names, channels=modes,
                                  counts={})
        for alpha in data['alphas']:
            cell = ag['counts'][str(alpha)] = {}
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
                if event == 'marked' and alpha == .01:
                    allowed = ['Raw', 'Center']+(data['additional'] if kind == 'mixed' else [])
                    matrix = hits.sum(axis=-1)/(reps*per_prompt)
                    ag['difference'] = compare(matrix, names, allowed, sample)
    table = np.array([data['meta']['prompts'][str(r['id'])]['lengths'] for r in rows])
    segmentation = {}
    cond = counts(data, 'conditional', 'marked', .01).sum(axis=-1)
    for j, view in enumerate(data['modes'][1:3], 1):
        diff = table[:, :, j]-table[:, :, 0]
        cell = segmentation[view] = {}
        for k, condition in [('shorter', diff < 0), ('equal', diff == 0), ('longer', diff > 0)]:
            cell[k] = dict(n=int(np.sum(condition)), marked=np.sum(
                cond[:, :, :, j]*condition[:, None, :], axis=(0, 2)).tolist())
    span = [s for row in rows for s in row['moments']['span']]
    values = {}
    for name in ('expected', 'observed', 'variance', 'empirical', 'upper_mean'):
        array = np.array([r['moments'][name] for r in rows])
        values[name] = (array.mean(axis=0) if name == 'upper_mean'
                        else array.mean(axis=(0, 2))).tolist()
    for name in ('limit', 'r2', 'r_max'):
        values[name] = np.mean([[item[name] for item in s] for s in span], axis=0).tolist()
    review = {k: {field: sum(int(r[field]) for r in group)
                  for field in ('ok', 'coherent', 'contradiction', 'repeat')}
              for k, group in reviews.items()}
    checks = dict(max_error=max(r['max_error'] for r in rows),
                  rank_loss=sum(item['dim'] > item['rank'] for s in span for item in s),
                  length=sum(r['length'] for r in rows), active=sum(r['active'] for r in rows),
                  actual_cos=float(np.mean([r['alternatives_cos'] for r in rows])),
                  cpu_s=sum(r['cpu_s'] for r in rows),
                  selected_second=sum(int(np.sum(r['balance'])) for r in rows))
    passed = {}
    for kind, floor in [('conditional', [.06, .04]), ('mixed', [.06])]:
        a = outputs[kind]
        hit = np.array(a['counts']['0.01']['marked']['total'][0])/a['n_fresh']
        passed[kind+'_power'] = bool(np.all(hit[1:len(floor)+1] >= floor))
        passed[kind+'_gain'] = bool(a['difference'][1]['delta'] >= .01)
    passed['null'] = all(max(a['counts']['0.01']['null']['total'][0][:3])/a['n_fresh'] <= .017
                         for a in outputs.values())
    passed['readability'] = review['mix']['ok'] >= 14
    return dict(n_prompts=n, series=data['seeds'], outputs=outputs, segmentation=segmentation,
                posterior=values, review=review, checks=checks, passed=passed, scale=all(passed.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'reviews', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = collect(json.loads(args.input.read_text()), json.loads(args.reviews.read_text()))
    print(result['passed'])
    for k, group in result['outputs'].items():
        print(k, group['n_fresh'], group['difference'][1])
        for method, name in enumerate(group['methods']):
            values = group['counts']['0.01']
            print(name, ' '.join(f'{a}/{b}' for a, b in zip(values['marked']['total'][method],
                                                             values['null']['total'][method], strict=True)))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
