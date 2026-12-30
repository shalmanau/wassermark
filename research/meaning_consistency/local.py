"""Exploratory S100-L. Compare selected-token vs remaining-mass KL on both paths."""
import argparse
from collections import Counter, defaultdict
import json
from math import exp, isfinite, log, log1p
from pathlib import Path
from statistics import mean

from .audit import recover, verify
from .compare import review, stats, write_csv
from .discrimination import auc
from .ranking import components, ranks
from .records import PROJECT, checksum


EPS = 1e-12
METHODS = ('fwd', 'worst', 'blend', 'local_max', 'local_sum', 'local_blend')


def path(x, y):
    """x and y are log probabilities of the same tokens under the same prefixes."""
    clipped = 0
    values = []
    for lx, ly in zip(x, y, strict=True):
        assert isfinite(lx) and isfinite(ly) and max(lx, ly) <= 1e-6
        raw_p, raw_q = exp(lx), exp(ly)
        p = min(1 - EPS, max(EPS, raw_p))
        q = min(1 - EPS, max(EPS, raw_q))
        clipped += (p != raw_p) + (q != raw_q)
        value = (p - q) * ((log(p) - log1p(-p)) - (log(q) - log1p(-q))) / 2
        assert value >= 0 and isfinite(value)
        values.append(value)
    return dict(peak=max(values), mass=sum(values), clipped=clipped)


def measure(original, rerun, traces):
    for field in ('inputs', 'metadata', 'rows', 'corpus', 'version', 'tokenizer', 'batch'):
        if original[field] != rerun[field]:
            raise ValueError(f'S100 inputs or scores changed in {field}')
    records = []
    for row, trace in zip(original['rows'], traces, strict=True):
        i, a, b, c, d = trace
        assert i == row['id']
        for field, scores, n in zip('abcd', (a, b, c, d), ('nu', 'nu', 'nv', 'nv'), strict=True):
            assert len(scores) == row[n] and sum(scores) / len(scores) == row[field]
        if row['exact_tokens']:
            assert a == c and b == d
        records.append(dict(id=i, u=path(a, b), v=path(c, d)))
    return records


def rank(rows, ids):
    results = components([rows[i] for i in ids], 'all')
    for r in results:
        item = rows[r['id']]
        r['local_sum'] = -max(item[k]['mass'] for k in ('u', 'v'))
        r['local_max'] = -max(item[k]['peak'] for k in ('u', 'v'))
    parts = [ranks(results, key) for key in ('fwd', 'align', 'local_sum')]
    for r in results:
        r['local_blend'] = -mean(a[r['id']] for a in parts)
    return results


def order(scores, key):
    return [s['id'] for s in sorted(scores, key=lambda x: (-x[key], x['id']))]


def tables(rows, records):
    for i, record in zip(rows, records, strict=True):
        assert record['id'] == i
        for direction in ('u', 'v'):
            item = record[direction]
            assert 0 <= item['peak'] <= item['mass'] and item['clipped'] >= 0
        if rows[i]['exact_tokens']:
            assert record['u'] == record['v']
        rows[i].update(record)
    exact = [i for i in rows if rows[i]['exact']]
    signal = [i for i in rows if rows[i]['signal']]
    accepted = {i: rows[i]['same'] > 0 for i in rows}
    matched, discrimination, viewed = [], [], []
    for pool, ids in [('all', list(rows)), ('signal', signal), ('exact', exact)]:
        scores = rank(rows, ids)
        sources = defaultdict(list)
        for s in scores:
            sources[rows[s['id']]['sid']].append(s)
        for key in METHODS:
            within = [v for group in sources.values() if (v := auc(group, key, accepted)) is not None]
            discrimination.append(dict(pool=pool, method=key, n=len(scores),
                                       auc=round(auc(scores, key, accepted), 6),
                                       sources=len(within), within_source_auc=round(mean(within), 6)))
            ranked = order(scores, key)
            for n in sorted({10, 25, 50, 100, 200, len(exact)}):
                if n <= len(ids):
                    matched.append(dict(pool=pool, method=key, **stats(rows, ranked[:n])))
    _, assignments = review(rows, PROJECT / 'ratings.json', raw=False)
    grades = {r['id']: r for r in assignments}
    scores = rank(rows, list(grades))
    for key in METHODS:
        selected = [grades[i] for i in order(scores, key)[:10]]
        counts = Counter(r['equal'] for r in selected)
        viewed.append(dict(method=key, n=len(selected), equivalent=counts['='],
                           doubt=counts['?'], changed=counts['!'],
                           natural=sum(r['change'] for r in selected),
                           usable=sum(r['equal'] == '=' and r['change'] for r in selected),
                           numbers=' '.join(str(r['number']) for r in selected)))
    return {'local_machine.csv': matched, 'local_discrimination.csv': discrimination,
            'local_review.csv': viewed}


def stored():
    return (json.loads((PROJECT / 'scores.json').read_text()),
            json.loads((PROJECT / 'controls.json').read_text()))


def audit():
    report, controls = stored()
    data = json.loads((PROJECT / 'local_scores.json').read_text())
    assert data['original'] == checksum(PROJECT / 'scores.json')
    assert data['eps'] == EPS
    for name, result in tables(recover(report, controls), data['rows']).items():
        verify(name, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('audit')
    score = sub.add_parser('score')
    score.add_argument('rerun', type=Path)
    score.add_argument('traces', type=Path)
    score.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'audit':
        audit()
        return
    original, controls = stored()
    rerun = json.loads(args.rerun.read_text())
    traces = json.loads(args.traces.read_text())
    records = measure(original, rerun, traces)
    results = tables(recover(original, controls), records)
    args.output.mkdir(parents=True, exist_ok=True)
    data = dict(original=checksum(PROJECT / 'scores.json'), eps=EPS,
                traces=checksum(args.traces), rerun_seconds=rerun['total'], rows=records)
    (args.output / 'local_scores.json').write_text(json.dumps(data, separators=(',', ':')) + '\n')
    for name, table in results.items():
        write_csv(args.output / name, table)
    clipped = sum(row[side]['clipped'] for row in records for side in ('u', 'v'))
    print('Matched all generation paths, scores and lengths for', len(records), 'pairs')
    print('Clipped token probabilities including repeats:', clipped)


if __name__ == '__main__':
    main()
