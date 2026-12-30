"""Static checks of S89 masks, ratings, ranks and false declarations."""
from collections import Counter
import json
from pathlib import Path

from .codec import CHECKS, SEEDS, choices

HERE = Path(__file__).parent


def main():
    report = json.loads((HERE/'joint.json').read_text())
    ratings = json.loads((HERE/'ratings.json').read_text())
    for lang in ('ru', 'en', ''):
        records = [d for d in report['articles'] if d['lang'].startswith(lang)]
        ranks, edits, summary = Counter(), Counter(), Counter()
        for d in records:
            assert d['source_split_ok']
            rating = ratings[d['id']]
            assert len(rating['reasons']) == 15
            assert d['facts'] == sorted(rating['facts']) and d['language'] == sorted(rating['language'])
            facts, language = set(d['facts']), set(d['language'])
            pool = d['pools']['guarded']
            keep = set(pool['summary']['positions'])
            summary.update({key:v for key,v in pool['summary'].items() if isinstance(v,int)})
            summary['facts'] += len(keep & facts)
            summary['language'] += len(keep & language)
            summary['both'] += len(keep & facts & language)
            vetted = d['pools']['vetted']['summary']
            assert set(vetted['positions']) == (keep & facts & language)
            summary['same_mt_vetted'] += vetted['same_mt']
            summary['same_words_vetted'] += vetted['same_words']
            for row in pool['records']:
                if row['method'] != 'pair' or row['check'] != 0:
                    continue
                rank, fixed = row['rank'], row['fixed_rank']
                assert row['reachable_bound'] in (0, 1 << (rank-fixed))
                ranks[(rank, fixed, row['reachable_bound'])] += 1
                for target, code in enumerate(row['masks']):
                    if code < 0:
                        continue
                    changed = {i+1 for i, j in enumerate(choices(code)) if j}
                    assert changed <= keep
                    assert (row['quality'][target] == '+') == (changed <= facts & language)
                    edits[len(changed)] += 1
                    summary['only_factual_edits'] += int(changed <= facts)
                    summary['only_natural_edits'] += int(changed <= language)
                    summary['only_approved_edits'] += int(changed <= facts & language)
        print(lang or 'both', dict(summary), dict(ranks), dict(edits))
    null = json.loads((HERE/'null.json').read_text())
    assert len(null['rows']) == 2*len(SEEDS)*len(CHECKS)
    for row in null['rows']:
        assert row['count'] == sum(row['histogram']) <= row['n']
        assert row['n'] == null['samples'][row['lang']]['selected']
        assert row['check'] != 0 or row['count'] == row['n']
        print(row['lang'], row['seed'], row['check'], row['count'], row['n'], row['cp95'])


if __name__ == '__main__':
    main()
