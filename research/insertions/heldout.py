"""H11. Matched content and independent empirical thresholds for each edit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from research.assignment.analysis import contrast, metrics
from research.assignment.batch import SEEDS, SKIP
from research.assignment.heldout import read
from wassermark.evaluation import empirical_threshold, rank_auc

from .edits import EDITS, divide, plan
from .pilot import evaluate


def score(splits, masks, seed):
    merged = {}
    for groups, edits in zip(splits, masks, strict=True):
        result = evaluate(groups, edits, seed, views=(1,), edits=EDITS)
        for (_, name), methods in result.items():
            dest = merged.setdefault(name, {})
            for method, v in methods.items():
                dest.setdefault(method, []).append(v)
    return {sc: {method: np.concatenate(v) for method, v in methods.items()}
            for sc, methods in merged.items()}


def report(scores):
    rows = []
    for edit, methods in scores.items():
        for method, x in methods.items():
            if len(x)%2 or not np.isfinite(x).all():
                raise ValueError('bad split')
            n = len(x)//2
            cal, test = x[:n,0], x[n:]
            for a in (.01,.001):
                t = empirical_threshold(cal, a)
                r = metrics(test > t, rank_auc(test[:,1],test[:,0]))
                rows.append(dict(edit=edit, method=method, alpha=a, n=n, threshold=t,
                                 skipped=(test==SKIP).sum(axis=0).tolist(), **r))
    return rows


def primary(scores):
    a = contrast(scores['replace']['U_linear6'], scores['independent']['U_linear6'])
    d = a['tpr_difference']
    a['passed'] = bool(d['delta'] >= .1-1.e-14 and d['lo'] > 0 and
                       a['mcnemar']['p'] < .05 and abs(a['fpr_delta']) <= .005+1.e-14)
    return a


def run(cache, out, languages):
    out.mkdir(parents=True, exist_ok=True)
    for lang in languages:
        data, signature = read(cache,lang)
        splits = [divide(x) for x in np.split(data, 2)]
        masks = [plan(lang,len(x),i) for i,x in enumerate(splits)]
        del data
        for seed in SEEDS:
            print('scoring',lang,seed,flush=True)
            scores = score(splits,masks,seed)
            result = dict(sha256=signature, seed=seed, language=lang,
                          contrast=primary(scores), rows=report(scores))
            path = out / f'{lang}-{seed}.json'
            tmp = path.with_suffix('.partial')
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            tmp.replace(path)
            print('saved',lang,seed,result['contrast']['tpr_difference'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--languages',nargs='+',choices=['rus','qqp'],default=['rus','qqp'])
    run(**vars(p.parse_args()))
