"""Reconcile the shuffled review with the frozen one-shot trials."""
from collections import Counter
import csv
import json
import random
from .measure import HERE


def verify():
    results=json.loads((HERE/'results.json').read_text())['rows']
    baseline=json.loads((HERE/'baseline.json').read_text())
    assert list(results)==list(baseline)
    ratings=list(csv.DictReader((HERE/'ratings.tsv').open(),delimiter='\t'))
    tests=[(name,t) for name,r in results.items() for t in r.get('trials',[]) if t['ok']]
    random.Random(13872).shuffle(tests)
    assert [t['code'] for _,t in tests]==[r['code'] for r in ratings]
    for lang in ('ru','en','all'):
        for m in ['h','да']:
            rows=[r for (name,t),r in zip(tests,ratings,strict=True) if t['message']==m
                  and (lang=='all' or name.startswith(lang))]
            issues={k:dict(Counter(r[k] for r in rows)) for k in ['meaning','grammar','style']}
            perfect=sum(r['meaning']==r['style']==r['grammar']=='0' for r in rows)
            print(lang,m,len(rows),perfect,issues)
    print('Offered',sum(r.get('total',0) for r in results.values()),
          'kept',sum(r.get('kept',0) for r in results.values()))
    print('Local',sum(b['ok'] for b in baseline.values()),'of',len(baseline))


if __name__=='__main__':verify()
