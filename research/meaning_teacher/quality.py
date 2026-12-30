"""Blind reconciliation only after scoring all pairs, no source documents in outputs."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys
import random

HERE=Path(__file__).parent


def code(name,payload):
    return sha256(f'a98AS{name}-{payload}.json'.encode()).hexdigest()[:9]


def prepare(w):
    source={q['id']:q['text'] for q in json.loads((w/'test.json').read_text())}
    rows=[]
    for trial in json.loads((HERE/'result.json').read_text()):
        name=trial['id']
        for r in trial['trials']:
            if r['seed'] or r['weak'] or not r['result']:continue
            bank=w/'teacher-packets'/(name+'-'+r['payload']+'.json')
            q=json.loads(bank.read_text())
            if sha256(q['text'].encode()).hexdigest()!=r['result']['sha256']:
                raise ValueError('different realization')
            rows.append(dict(code=code(name,r['payload']),source=source[name],result=q['text'],
                  changes=[[source[name][e['start']:e['end']],e['text']] for e in q['edits']]))
    random.Random(421).shuffle(rows)
    d=w/'teacher-review'
    d.mkdir(exist_ok=True)
    (d/'new-blind.jsonl').write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in rows))


def rate():
    with (HERE/'ratings.tsv').open() as f:
        labels=list(csv.DictReader(f,delimiter='\t'))
    rates={q['code']:tuple(int(q[k]) for k in ('meaning','grammar','style')) for q in labels}
    assert len(labels)==len(rates)
    data=json.loads((HERE/'result.json').read_text())
    output={}
    for i,first in enumerate(data[0]['trials']):
        if first['seed'] or first['weak']:continue
        msg=first['payload']
        cases=[]
        for d in data:
            t=d['trials'][i]
            assert t['payload']==msg
            if t['result']:
                c=code(d['id'],msg)
                cases.append((c,rates.pop(c),t['result']))
        detail={c:r['sha256'] for c,_,r in cases}
        direct=Counter(v for _,_,r in cases for v in r['random_positions'])
        inside=sum((Counter(r['edited_positions']) for _,_,r in cases),Counter())
        result=dict(n=len(data),exact=len(cases),protected=sum(r['mode']=='A' for _,_,r in cases),
          retyped=sum(r['retyped']=='right' for _,_,r in cases),
          single=direct,inside=inside,no_severe=sum(max(v)<2 for _,v,_ in cases),
          preserved=sum(v[0]==v[1]==0 and v[2]<2 for _,v,_ in cases),
          no_comments=sum(not any(v) for _,v,_ in cases),
          median_edits=statistics.median(r['edits'] for _,_,r in cases) if cases else None,
          median_read_ms=round(1000*statistics.median(r['read_s'] for _,_,r in cases),3) if cases else None)
        print(msg,result)
        result['texts']=detail
        output[msg]=result
    assert not rates
    (HERE/'quality.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:prepare(Path(sys.argv[1]))
    else:rate()
