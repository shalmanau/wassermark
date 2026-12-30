"""Recompute the S89-B full byte report from per-message traces."""
from collections import Counter
import json
from math import prod
from pathlib import Path

from .codec import choices

HERE = Path(__file__).parent


def main():
    report = json.loads((HERE/'byte.json').read_text())
    reference = json.loads((HERE/'editor_run.json').read_text())
    assert all(value == reference['cache'][name]['sha256'] for name,value in report['cache'].items())
    totals = {'source':Counter(), 'pair':Counter()}
    for doc in report['articles']:
        print(doc['id'], prod(doc['sizes']))
        for row in doc['records']:
            stats = Counter(row['stats'])
            observed = Counter()
            assert len(row['masks']) == 256 and all(len(s)==512 for s in row['trace'].values())
            for value, code in enumerate(row['masks']):
                if code < 0:
                    observed['sender_refusal'] += 1
                else:
                    observed['sent'] += 1
                    digits = choices(code)
                    assert all(0 <= j < n for j,n in zip(digits,doc['sizes'],strict=True))
                    observed['edits'] += sum(bool(x) for x in digits)
                for ch, trace in row['trace'].items():
                    mark = trace[value*2:value*2+2]
                    assert (mark == '--') == (code < 0)
                    if code < 0:
                        continue
                    if mark == '..':
                        observed[ch+'_refusal'] += 1
                    elif int(mark, 16) == value:
                        observed[ch] += 1
                    else:
                        observed[ch+'_wrong'] += 1
            assert observed == Counter({key:n for key,n in stats.items() if key != 'distance'})
            assert stats['clean'] == stats['sent']
            solves = row['counts']
            if row['method'] == 'pair':
                assert len(solves) == 256
                assert all((n > 0) == (code >= 0) for n,code in zip(solves,row['masks'],strict=True))
                assert stats['sent'] == stats['mt']
                stats['assignments'] += sum(solves)
            print(row['method'], row['seed'], *(stats[c] for c in ['sent','mt','assignments','edits']))
            totals[row['method']].update(stats)
    for method,total in totals.items():
        assert total['sent']+total['sender_refusal'] == 3072
        print(method, dict(total))
    for row in report['null']['rows']:
        print(row)


if __name__ == '__main__':
    main()
