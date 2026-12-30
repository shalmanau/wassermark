"""Combine strata and anonymous grades only after finishing the independent review."""
import csv
from collections import Counter
import json
from pathlib import Path
import math

FOLDER=Path(__file__).parent


def report(rows):
    counts=Counter(r['score'] for r in rows)
    return dict(n=len(rows),same=sum(n for i,n in counts.items() if i&4),
                natural=sum(n for i,n in counts.items() if i&1),
                correct=sum(n for i,n in counts.items() if i&2),
                all=counts[7],both_no_meaning=counts[3])


def pool(r):
    if r['qwen'] and r['t5']:return 'both'
    if r['qwen']>=2:return 'qwen'
    if r['t5']>=2:return 't5'
    return 'one'


def main():
    rows=json.loads((FOLDER/'scores.json').read_text())
    inputs={r['id']:r for r in rows}
    ratings=list(csv.DictReader((FOLDER/'rating.csv').open()))
    assert len(inputs)==768 and len(ratings)==len({r['id'] for r in ratings})==220
    for r in ratings:
        inputs[r['id']]['score']=int(r['score'])
    graded=[r for r in rows if 'score' in r]
    stats={'total':report(graded)}
    for k in ('one','t5','qwen','both'):
        got=[r for r in graded if pool(r)==k]
        stats[k]=dict(candidates=sum(pool(r)==k for r in rows),**report(got))
    stats['two_models_or_qwen_repeat']=report([r for r in graded if pool(r) in {'both','qwen'}])
    for name in ('direct','reverse','fluency','minimum','sum','direction','qwen','t5'):
        def strength(r):
            if name=='minimum':return min(r['direct'],r['reverse'])
            if name=='sum':return r['direct']+r['reverse']
            if name=='direction':return r['direct']-r['reverse']
            return r[name]
        ordered=sorted(graded,key=strength,reverse=True)
        stats['rating_'+name]={n:report(ordered[:n]) for n in (10,25,50)}
    (FOLDER/'outcome.json').write_text(json.dumps(stats,indent=2)+'\n')
    for k,v in stats.items():print(k,(v.get('all'),v.get('n'),v.get('same')) if 'n' in v else [x['all'] for x in v.values()])


if __name__=='__main__':main()
