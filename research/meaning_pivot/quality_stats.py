"""Recompute exact S97-Q rates from per-message choices and read traces."""
import argparse
from collections import defaultdict, Counter
import csv
from itertools import product
import json
from pathlib import Path
import sys

from research.meaning_joint.codec import SEEDS,choices
from .data import PROJECT
from .symbol import PROFILES

POOLS=('free','guarded','free_approved','guarded_approved','one','full')


def verify(r):
    n=1<<r['bits']
    assert len(r['quality'])==len(r['masks'])==n
    assert all(len(s)==2*n for s in r['trace'].values())
    assert r['reachable']<=min(1<<(r['bits']+r['check']),r['combinations'])
    counts=Counter()
    for i,(code,q) in enumerate(zip(r['masks'],r['quality'],strict=True)):
        a,b=[r['trace'][ch][2*i:2*i+2] for ch in ('clean','mt')]
        assert (code<0)==(q=='-')==(a=='--')==(b=='--')
        if code<0:
            counts['sender_refusal']+=1
            continue
        if r['pool'].endswith('_approved'):
            assert q=='+'
        counts['sent']+=1
        counts['unchanged']+=int(code==0)
        counts['edits']+=sum(bool(v) for v in choices(code))
        if a==b=='!!':
            counts['boundary_failure']+=1
            continue
        expected=f'{i:02x}'
        counts['clean']+=int(a==expected)
        counts['mt']+=int(b==expected)
        counts['pair']+=int(a==b==expected)
        counts['approved_pair']+=int(q=='+' and a==b==expected)
    assert counts==Counter(r['counts'])
    counts.update(trials=n,reachable=r['reachable'],total=1<<(r['bits']+r['check']),
                  positions=r['slots'],nrows=1)
    return counts


def summarize(report,by_doc=False):
    base=json.loads((PROJECT/'plain.json').read_text())
    ref={(r['id'],r['seed'],r['bits']):r['masks'] for r in base['records']}
    docs={k[0] for k in ref}
    rows=report['records']
    expected=set(product(docs,POOLS,SEEDS,PROFILES))
    got={(r['id'],r['pool'],r['seed'],(r['bits'],r['check'])) for r in rows}
    assert got==expected and len(got)==len(rows)
    groups=defaultdict(Counter)
    for r in rows:
        key=(r['bits'],r['check'],r['pool'],r['id'] if by_doc else 'all')
        groups[key].update(verify(r))
        if key[2]=='full' and key[0] in (4,8) and key[1]==7:
            assert r['masks']==ref[(r['id'],r['seed'],key[0])]
    for key,counts in sorted(groups.items()):
        assert counts['positions']%len(SEEDS)==0
        counts['positions']//=len(SEEDS)
        yield key,counts


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path,nargs='?',default=PROJECT/'quality.json')
    parser.add_argument('--articles',action='store_true')
    args=parser.parse_args()
    keys=('positions','trials','sent','pair','approved_pair','edits','unchanged',
          'boundary_failure','clean','mt','reachable','total')
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['bits','k','pool','document',*keys])
    for key,counts in summarize(json.loads(args.report.read_text()),args.articles):
        out.writerow([*key,*(counts[k] if k!='approved_pair' or key[2] not in ('one','full') else ''
                             for k in keys)])
