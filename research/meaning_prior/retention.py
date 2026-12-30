"""Diagnose label collapse vs sign reversal after MT, following TRANSFER_PLAN.md."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr

from wassermark.minilm import MiniLM
from .pilot import LETTERS, SEEDS, build_readers, lookup_train, policy, shape
from .prepare import N, load_corpus


def raw_shape(s):
    return [len(s), len(LETTERS.findall(s)), *shape(s)[2:9]]


def sign(z):
    return int(np.sign(z)) if abs(z) >= 1e-12 else 0


def transitions(a, b):
    out = Counter()
    for x, y in zip(a, b, strict=True):
        x, y = sign(x), sign(y)
        out['pairs'] += 1
        if not x:
            out['indistinguishable'] += 1
            out['new_distinction'] += int(bool(y))
            continue
        out['writable'] += 1
        out['stable' if y == x else 'reversed' if y else 'collapsed'] += 1
    assert out['stable'] + out['reversed'] + out['collapsed'] == out['writable']
    return out


def evaluate(rows, classify):
    source, mt = [], []
    stats = Counter()
    for i, row in rows:
        a, b = [classify(text, i) for text in row['clean']]
        x, y = [classify(text, i) for text in row['mt']]
        source.append(b-a)
        mt.append(y-x)
        stats['individual_equal'] += int(a == x) + int(b == y)
        stats['original_one'] += int(a == 1)
        stats['t5_zero'] += int(b == 0)
        stats['mt_original_one'] += int(x == 1)
        stats['mt_t5_zero'] += int(y == 0)
    stats.update(transitions(source, mt))
    return stats


def shapes(rows):
    names = ('chars', 'words', 'unique_ratio', 'mean_length', 'max_length',
             'digits', 'uppercase', 'short_ratio', 'punct_ratio')
    values = np.asarray([[[raw_shape(s) for s in row[ch]] for ch in ('clean', 'mt')] for _,row in rows])
    delta = values[:,:,1,:] - values[:,:,0,:]
    stats = {}
    for i, name in enumerate(names):
        a,b = delta[:,0,i], delta[:,1,i]
        rho = float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None
        stats[name] = dict(transitions(a, b), rho=round(rho, 4) if rho is not None else None)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'encoder', 'cache', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    docs = load_corpus(args.corpus)
    pilot = json.loads(Path(__file__).with_name('pilot.json').read_text())
    reports = {d['id']:d['guarded'] for d in pilot['articles']}

    def maps(kind):
        return {lang:json.loads((args.cache/f'{lang}-{kind}.json').read_text())['data']
                for lang in ('ru', 'en')}

    train, test = lookup_train(docs, maps('mt'), maps('rephrase'))
    assert len(train) == pilot['train_pairs']
    vector = lru_cache(maxsize=None)(MiniLM(args.encoder).encode)
    readers = build_readers(train, vector)
    groups = {'ru':[], 'en':[], 'both':[]}
    by_doc = {}
    for doc, pairs in test:
        usable = [(i, row) for i, row in enumerate(pairs) if policy(doc, row, i, vector)[0]]
        groups[doc['lang']].extend(usable)
        groups['both'].extend(usable)
        stats = {name:evaluate(usable, method) for name, method in readers.items()}
        stats['rp'] = Counter()
        for seed in SEEDS:
            directions = np.random.default_rng([seed, 87]).normal(size=(N, 384))
            stats['rp'].update(evaluate(usable, lambda s, i: int(vector(s) @ directions[i] >= 0)))
        main_counts = reports[doc['id']]
        assert len(usable) == main_counts['eligible']
        for name, result in stats.items():
            for field in ('writable','stable'):
                assert result[field] * (1 if name == 'rp' else len(SEEDS)) == main_counts[name].get(field, 0)
        by_doc[doc['id']] = stats
        print(doc['id'], len(usable), round(time.process_time()-cpu, 2), flush=True)
    by_language = {}
    for lang, rows in groups.items():
        total = {name:Counter() for name in [*readers,'rp']}
        for code, stats in by_doc.items():
            if lang != 'both' and not code.startswith(lang):
                continue
            for name, result in stats.items():
                total[name].update(result)
        by_language[lang] = dict(classifiers=total, shape=shapes(rows))
    report = dict(articles=by_doc, summary=by_language,
                  seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
