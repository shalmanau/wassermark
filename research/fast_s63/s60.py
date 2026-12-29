"""S63-E2 paired diagnostics on the blinded, frozen S60 7B gate."""
from __future__ import annotations

from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path

from research.grounded_s60.items import ITEMS
from wassermark.wordcode import words
from .bottleneck import paired, passed


HERE = Path(__file__).parent
ROOT = HERE.parent / 'grounded_s60'
FOLDER = ROOT / 'evidence' / 'paired' / 'profile'
MODELS = ('fast', 'ar')
MODES = ('question', 'notes')
ARMS = ('plain', 'pivot')


def phrases(xs, k):
    return [tuple(xs[i:i+k]) for i in range(len(xs)-k+1)]


def repeated(xs, k):
    first = {}
    again = []
    for i, phrase in enumerate(phrases(xs, k)):
        if first.setdefault(phrase, i) <= i-k:
            again.append(i)
    return again


def repetition(text, reference):
    """Count every later window once, irrespective of how often it occurred."""
    xs = words(text)
    ys = set(phrases(words(reference), 4))
    four = phrases(xs, 4)
    where = repeated(xs, 4)
    copied = sum(t in ys for t in four)
    covered = {i+j for i in where for j in range(4)}
    # If two disjoint copies fit, so do their shorter prefixes.
    lo, hi = 0, len(xs)//2 + 1
    while lo + 1 < hi:
        mid = (lo + hi)//2
        if repeated(xs, mid):
            lo = mid
        else:
            hi = mid
    return dict(words=len(xs), doubled=sum(x == y for x, y in zip(xs, xs[1:])),
                repeat4=len(where), repeat8=len(repeated(xs, 8)), longest=lo,
                covered4=len(covered), covered_share=len(covered)/len(xs) if xs else 0.,
                repeat4_from_ref=sum(four[i] in ys for i in where),
                copy_share=copied/len(four) if four else None)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def extract():
    sha = read(ROOT / 'audit_paired_gate.json')
    for fname, expected in sha.items():
        if digest(FOLDER / fname) != expected:
            raise ValueError(f'S60 evidence changed: {fname}')
    grades = read(ROOT / 'quality_paired_gate.json')
    scores = read(ROOT / 'scores_paired_gate.json')
    result = {}
    for model in MODELS:
        for record in map(json.loads, (FOLDER / (model+'.jsonl')).read_bytes().splitlines()):
            topic = int(record['source'].split('-')[1])
            tag = '-'.join([model, record['source'], record['arm']])
            assert topic in range(1, 5) and record['source'] == f"en-{topic:02d}-{record['mode']}"
            assert record['model'] == model and tag not in result
            a, b = [grades[g]['rows'][tag]['marks'] for g in ('1', '2')]
            marks = passed(a, b)
            score = scores[tag]['measures']['pivot']['calibrated']
            row = repetition(record['text'], ITEMS[topic-1][2])
            assert row['words'] == scores[tag]['nwords']
            result[tag] = dict(topic=topic, judges=[a,b], signs=''.join(str(int(marks[k])) for k in 'CFLER'),
                               read=score['clean'] <= .01, cert=score['worst'] <= .01,
                               **marks, **row)
    assert len(result) == 32 and set(result) == set(scores)
    assert all(set(grades[g]['rows']) == set(scores) for g in ('1','2'))
    return result


def group(rows):
    x = dict(n=len(rows))
    for k in [*'CFLER', 'S','T','read','cert','full','except_E']:
        x[k] = sum(v[k] for v in rows)
    x['S_and_read'] = sum(v['S'] and v['read'] for v in rows)
    x['full_and_cert'] = sum(v['full'] and v['cert'] for v in rows)
    for k in ('doubled','repeat4','repeat8','covered4','repeat4_from_ref','words'):
        x[k] = sum(v[k] for v in rows)
        x['positive_'+k] = sum(v[k]>0 for v in rows)
    x['covered_share'] = x['covered4']/x['words'] if x['words'] else 0.
    x['longest'] = max(v['longest'] for v in rows)
    x['mean_copy_share'] = sum(v['copy_share'] or 0. for v in rows)/len(rows)
    x['S_cross_T'] = paired([v['S'] for v in rows], [v['T'] for v in rows])
    x['repeat_vs_R'] = {k:dict(Counter(str(int(v[k]>0))+str(int(v['R'])) for v in rows))
                        for k in ('doubled','repeat4','repeat8')}
    return x


def summary():
    raw = extract()
    original = read(ROOT / 'report_paired_gate.json')['groups']
    groups, cross = {}, {}
    for model, mode, arm in itertools.product(MODELS, MODES, ARMS):
        key = '-'.join([model, mode, arm])
        values = [raw[f'{model}-en-{i:02d}-{mode}-{arm}'] for i in range(1,5)]
        groups[key] = g = group(values)
        target = original[model+'-en'][mode]['arms'][arm]
        assert math.isclose(target['mean_copy_fraction'], g['mean_copy_share'], abs_tol=1e-14)
    for model in MODELS:
        for varying, fixed in [(MODES, arm) for arm in ARMS] + [(ARMS, mode) for mode in MODES]:
            rows = [[raw[f'{model}-en-{i:02d}-{v}-{fixed}' if varying == MODES
                         else f'{model}-en-{i:02d}-{fixed}-{v}'] for i in range(1,5)] for v in varying]
            cross[model+'-'+fixed] = {
                k:paired(*([v[k] for v in arr] for arr in rows))
                for k in [*'CFLER','S','T','full','read','cert']}
    return dict(checksums={f:digest(ROOT/f) for f in ('scores_paired_gate.json','audit_paired_gate.json',
                'quality_paired_gate.json','report_paired_gate.json','items.py')},
                groups=groups, cross=cross, raw=raw, all_repeat_vs_R=group(list(raw.values()))['repeat_vs_R'])


if __name__ == '__main__':
    data = summary()
    (HERE/'s60.json').write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    for key, x in data['groups'].items():
        print(key, ''.join(str(x[k]) for k in 'CFLER'),
              *(x[k] for k in ('S','T','full','read','cert','S_and_read','full_and_cert',
                                'positive_doubled','doubled','positive_repeat4','repeat4','positive_repeat8',
                                'repeat8','repeat4_from_ref','longest','covered4','words')))
    print(data['all_repeat_vs_R'])
    for key, x in data['cross'].items():
        print(key, x['S'], x['T'])
