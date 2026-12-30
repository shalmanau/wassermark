"""Recompute all S89 tables from recorded per-message reads. No model needed."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .codec import CHECKS, SEEDS, choices
from .run import CHANNELS, HEX, METHODS

HERE = Path(__file__).parent


def counts(r):
    total = Counter(trials=16, n=1, rank=r['rank'], columns=r['columns'],
                    upper=r['reachable_bound'], nullity=r['columns']-r['rank'])
    for key in ['edits', 'distance', 'unchanged', 'order_only', 'order_effect']:
        total[key] += r[key]
    assert set(r['trace']) == set(CHANNELS)
    assert len(r['masks']) == len(r['quality']) == 16
    assert all(len(s) == 16 for s in r['trace'].values())
    assert r['order_effect'] <= r['order_only'] <= r['edits']
    for value, mask in enumerate(r['masks']):
        quality = r['quality'][value]
        obs = {ch:trace[value] for ch, trace in r['trace'].items()}
        if mask == -1:
            assert quality == '-' and set(obs.values()) == {'-'}
            total['sender_refusal'] += 1
            continue
        assert quality in ('+', 'x')
        total['sent'] += 1
        total['edited'] += sum(bool(j) for j in choices(mask))
        total['quality'] += quality == '+'
        hit = set()
        for ch, mark in obs.items():
            assert mark in HEX + '.!'
            if mark == HEX[value]:
                total[ch] += 1
                hit.add(ch)
            elif mark == '.':
                total[ch+'_refusal'] += 1
            elif mark == '!':
                total[ch+'_split'] += 1
            else:
                total[ch+'_wrong'] += 1
            if ch in METHODS[r['method']]:
                assert mark in (HEX[value], '!')
        assert 'clean' in hit
        if 'mt' in hit:
            total['pair'] += 1
            total['quality_pair'] += quality == '+'
            for ch in ('beam', 'back', 'para', 'de'):
                total['pair_'+ch] += ch in hit
            total['quality_pair_beam'] += quality == '+' and 'beam' in hit
            total['all'] += len(hit) == len(CHANNELS)
    assert total['edited'] == r['edits']
    assert total['sent'] == 16 - total['sender_refusal']
    assert total['sent'] <= r['reachable_bound']
    assert not r['binary'] or total['sent'] == r['reachable_bound']
    return total


def aggregate(docs, pool, k, method):
    out = Counter()
    for doc in docs:
        records = doc['pools'][pool]['records']
        selected = [r for r in records if r['check'] == k and r['method'] == method]
        assert [r['seed'] for r in selected] == list(SEEDS)
        for record in selected:
            out.update(counts(record))
    return out


def interval(docs):
    rng = np.random.default_rng(89)
    samples = []
    for lang in ('ru', 'en'):
        vals = [aggregate([d], 'guarded', 0, 'pair')['pair'] -
                aggregate([d], 'guarded', 0, 'source')['pair'] for d in docs if d['lang']==lang]
        assert len(vals) == 6
        samples.append(rng.choice(vals, (5000, len(vals))).mean(1)/48)
    return np.quantile(np.mean(samples, axis=0), [.025, .975]).round(6).tolist()


def verify(docs, editor):
    if not editor:
        m87 = json.loads((HERE.parent/'meaning_prior'/'pilot.json').read_text())['articles']
        assert len(docs) == 12
        for d, earlier in zip(docs, m87, strict=True):
            assert d['id'] == earlier['id']
            for pool in ('guarded', 'free'):
                assert len(d['pools'][pool]['summary']['positions']) == earlier[pool]['eligible']
    else:
        assert len(docs) == 4
    for doc in docs:
        for name, pool in doc['pools'].items():
            for record in pool['records']:
                stats = counts(record)
                assert stats['columns'] == pool['summary']['alternatives']
                if name in ('vetted', 'first', 'full'):
                    assert stats['quality'] == stats['sent']
                if record['method'] == 'source':
                    assert not stats['order_only']
                if record['method'] == 'pair':
                    assert stats['order_only'] == stats['order_effect']
                if record['binary']:
                    for mask in record['masks']:
                        if mask >= 0:
                            assert max(choices(mask)) <= 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--lang', choices=('ru', 'en'))
    parser.add_argument('--csv', action='store_true')
    args = parser.parse_args()
    docs = json.loads(args.report.read_text())['articles']
    editor = 'full' in docs[0]['pools']
    verify(docs, editor)
    if not editor and not args.csv:
        print('95% paired interval', interval(docs))
    if args.lang:
        docs = [d for d in docs if d['lang'] == args.lang]
    if not docs:
        raise ValueError('No documents for selected language')
    columns = ['sent', 'mt', 'beam', 'back', 'para', 'de', 'pair_beam', 'pair_back',
               'pair_para', 'pair_de', 'all', 'quality', 'quality_pair', 'quality_pair_beam',
               'edits', 'distance', 'unchanged', 'rank', 'nullity', 'upper', 'order_only', 'order_effect']
    sep = ',' if args.csv else ' '
    if args.csv:
        columns += ['trials', 'n', 'columns', 'sender_refusal', 'clean']
        columns += [ch+'_'+suffix for ch in CHANNELS for suffix in ('split','wrong','refusal')]
    print('pool', 'check', 'method', *columns, sep=sep)
    for pool in docs[0]['pools']:
        for k in CHECKS:
            for method in METHODS:
                if method == 'pairbeam' and not editor:
                    continue
                stats = aggregate(docs, pool, k, method)
                print(pool, k, method, *(stats[key] for key in columns), sep=sep)


if __name__ == '__main__':
    main()
