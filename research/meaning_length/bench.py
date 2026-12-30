"""Public long prose assay. Do not select any document or message by success."""
from pathlib import Path
import json
import sys
import hashlib
import time
from collections import Counter
import re
from dataclasses import asdict

from wassermark.meaning_text import Edit,estimate,encode,decode,words,WORD_RE
from wassermark.meaning_sparse import read_all


def messages():
    yield from ('h','я','да','Сова','6wYqT2Zp')
    for i in range(5):yield hashlib.sha256(f'wassermark-length/{i}'.encode()).digest()[:8].hex()


def check(doc,edits,mail):
    t=time.monotonic()
    q=encode(doc,mail,edits)
    seconds=time.monotonic()-t
    if not q or not q.edits:return dict(wrote=False),None
    assert decode(q.text).message==mail and read_all(q.text).message==mail
    after=read_all(' '.join(q.text.upper().replace('Ё','Е').split()))
    assert after and after.message==mail
    ms=list(WORD_RE.finditer(q.text))
    changes=[]
    for j in (3,len(ms)//2,len(ms)-4):
        word='наблюдение' if ms[j].group()!='наблюдение' else 'пример'
        changed=q.text[:ms[j].start()]+word+q.text[ms[j].end():]
        got=read_all(changed)
        changes.append('ok' if got and got.message==mail else 'other' if got else 'none')
    return dict(wrote=True,seconds=round(seconds,4),chars=len(q.text),protected=q.protected,
                bits=q.width,edits=len(q.edits),years=sum('year' in e.kind for e in q.edits),
                sha256=hashlib.sha256(q.text.encode()).hexdigest(),changed=changes),asdict(q)


def bench(w,output):
    rows=json.loads((w/'s115.json').read_text())
    folder=w/'longdata'
    edits={r['id']:r for r in map(json.loads,(folder/'edits.jsonl').read_text().splitlines())}
    assert len(edits)==len(rows)
    results=[]
    for row in rows:
        rec=edits[row['id']]
        full=[Edit(**e) for e in rec['edits']]
        grammar=[e for e in full if not e.kind.startswith('subject')]
        memo={}
        for name,options in (('grammar',grammar),('both',full)):
            key=tuple(options)
            if key not in memo:
                output_data={}
                cases={}
                for msg in messages():
                    info,packet=check(row['text'],options,msg)
                    cases[msg]=info
                    if packet:output_data[msg]=packet
                memo[key]=cases
                if output_data:
                    (folder/(row['id']+'-packet.json')).write_text(json.dumps(output_data,ensure_ascii=False))
            cases=memo[key]
            result=dict(id=row['id'],group=row['group'],method=name,choices=len(options),
                        bound=round(estimate(row['text'],options),3),seconds=rec['seconds'],messages=cases)
            results.append(result)
            if name=='both':
                print(row['id'],result['bound'],''.join('A' if v.get('protected') else 'B' if v.get('wrote') else '-' for v in cases.values()),flush=True)
        output.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':bench(*map(Path,sys.argv[1:]))
