"""Reproduce the masked pairing and reconcile the independent complete-document audit."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

HERE=Path(__file__).parent


def pairs(w):
    rows=json.loads((HERE.parent/'meaning_studio/test.json').read_text())
    rng=random.Random(13734)
    choices=[['teacher-packets','minimal'],['minimal','teacher-packets']]*12
    rng.shuffle(choices)
    protocol=[]
    for r in rows:
        for msg in ['h','да']:
            name=r['id']+'-'+msg+'.json'
            code=hashlib.sha256(('xw43'+name).encode()).hexdigest()[:8]
            order=choices.pop()
            protocol.append((code,r['id'],msg,order))
    rng.shuffle(protocol)
    if w:
        lab=w/'blind133'
        lab.mkdir(exist_ok=True)
        source={r['id']:r['text'] for r in json.loads((w/'test.json').read_text())}
        with (lab/'inputs.jsonl').open('w') as stream:
            for code,doc,msg,order in protocol:
                s=source[doc]
                pair=dict(code=code,source=s)
                for label,method in zip(['A','B'],order,strict=True):
                    d=json.loads((w/method/f'{doc}-{msg}.json').read_text())
                    pair[label]=dict(text=d['text'],edits=[[s[e['start']:e['end']],e['text']] for e in d['edits']])
                print(json.dumps(pair,ensure_ascii=False),file=stream)
        return
    with (HERE/'pairs.tsv').open() as f:
        ratings=list(csv.DictReader(f,delimiter='\t'))
    votes=Counter()
    outcome={q:Counter() for q in ['h','да']}
    for (code,doc,msg,order),r in zip(protocol,ratings,strict=True):
        if code!=r['code']:raise ValueError('incompatible pair sequence')
        who=order['AB'.index(r['preference'])] if r['preference']!='=' else 'tie'
        votes[doc]+=dict(minimal=1,tie=0).get(who,-1)
        outcome[msg]['pref-'+who]+=1
        for label,method in zip('ab',order,strict=True):
            grade=[int(r[metric+label]) for metric in 'mgs']
            if max(grade)<2:outcome[msg]['acceptable-'+method]+=1
            if grade[:2]==[0,0] and grade[-1]<2:outcome[msg]['precise-'+method]+=1
    print(outcome)
    print(votes)


if __name__=='__main__':pairs(Path(sys.argv[1]) if len(sys.argv)>1 else None)
