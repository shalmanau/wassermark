"""Recompute the M87 tables and sanity-check the decoder without downloading weights."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .pilot import BOOK, N, SEEDS, nearest, paired, read

HERE = Path(__file__).parent


def check_pilot():
    assert BOOK.shape == (16, N)
    assert set((BOOK[:, None] != BOOK).sum(-1).ravel()) == {0, 8}
    for seed in SEEDS:
        code = BOOK ^ np.random.default_rng(seed).integers(0, 2, N)
        for value, expected in enumerate(code):
            assert nearest(expected, code) == value
            corrupt = expected.copy()
            corrupt[[0, 3, 10]] ^= 1
            assert nearest(corrupt, code) == value
            text = ' '.join('Альфа.' if b else 'Бета.' for b in expected)
            assert read(text, lambda s, pos: int(s == 'Альфа.'), code) == value
        assert read(' ', lambda s, pos: 0, code) is None
        tie = code[0].copy()
        tie[np.flatnonzero(code[1] != code[0])[:4]] ^= 1
        assert nearest(tie, code) is None
    data = json.loads((HERE/'pilot.json').read_text())
    rows = data['articles']
    assert len({*data['train_ids'], *(x['id'] for x in rows)}) == 24
    assert len(rows) == 12 and data['train_pairs'] == 180 and data['excluded_pairs'] == 0
    assert paired(rows) == data['paired_difference_interval']
    columns = ('writable','stable','changes','clean','mt','para','joint','all',
               'clean_abstain','mt_abstain','para_abstain')
    for policy in ['guarded', 'free']:
        for lang in ['ru', 'en', '']:
            subset = [x[policy] for x in rows if x['id'].startswith(lang)]
            print(policy, lang or 'both', 'eligible', sum(x['eligible'] for x in subset))
            print('method', *columns)
            for m in ['full','plain','char','shape','vector','rp']:
                for row in subset:
                    stats = Counter(row[m])
                    assert stats['stable'] <= stats['writable'] <= 3*row['eligible']
                    assert stats['changes'] == stats['writable']*8
                    assert stats['all'] <= stats['joint'] <= min(stats['mt'], stats['clean'])
                    for k in ('clean', 'para', 'mt'):
                        assert stats[k]+stats[k+'_abstain'] <= 48
                total = sum((Counter(x[m]) for x in subset), Counter())
                print(m, *(total[k] for k in columns))


def check_ueoka():
    data = json.loads((HERE/'ueoka.json').read_text())
    assert len(data['articles']) == 6
    overall = Counter()
    for doc in data['articles']:
        assert len(doc['outcomes']) == 16 and doc['mt_tokens_max'] <= 256
        count = Counter()
        for value, row in enumerate(doc['outcomes']):
            match = {k: row[k] == f'{value:04b}' for k in ('clean','mt')}
            count['encoded'] += row['encoded']
            count['joint'] += row['encoded'] and all(match.values())
            for k, ok in match.items():
                count[k] += row['encoded'] and ok
                count[k+'_raw'] += ok
                if not ok:
                    count[k+'_'+('wrong' if row[k].isdigit() else row[k])] += 1
        print(doc['id'], doc['unique'], count)
        overall.update(count)
    print('M87-U', overall)


if __name__ == '__main__':
    check_pilot()
    check_ueoka()
