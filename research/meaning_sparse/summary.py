"""Numerators, refusals and damage from the full blind readers."""
from collections import Counter
import json
from pathlib import Path


def summarize(rows,source=None):
    counts={}
    for r in rows:
        if source is not None and r['source']!=source:continue
        for item in r['records']:
            for method,stats in item['results'].items():
                q=counts.setdefault(method,dict(n=0,yes=0,docs=set(),profiles=Counter(),random=Counter(),anchor=Counter()))
                q['n']+=1
                if stats is not None:
                    q['yes']+=1
                    q['docs'].add(r['id'])
                    q['profiles'][stats['profile']]+=1
                    for k in ('anchor','random'):
                        q[k].update(stats[k])
    for m,c in counts.items():
        c['docs']=len(c['docs'])
        if source is None:print(m,c['yes'],c['docs'],dict(c['profiles']),dict(c['random']),dict(c['anchor']))
    return counts


if __name__=='__main__':
    root=Path(__file__).parent
    records=json.loads((root/'attacks.json').read_text())
    r={key or 'all':summarize(records,key) for key in (None,'fast','combined')}
    (root/'summary.json').write_text(json.dumps(r,indent=2)+'\n')
