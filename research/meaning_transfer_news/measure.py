"""Frozen first-response test. The reveal request contains the document only."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

from wassermark.meaning_provider import proposals, read, prompt, InvalidInput, Refusal

HERE = Path(__file__).parent
CASES = [('h',0),('да',0),('Сова',0),('036cf7c6aea61b1f',0),('h',1)]


def digest(s):
    return sha256(s.encode() if isinstance(s,str) else s).hexdigest()


def api(port, action, **data):
    req=Request(f'http://127.0.0.1:{port}/api/{action}',json.dumps(data).encode(),
        headers={'Content-Type':'application/json','X-Wassermark':'1'})
    with build_opener(ProxyHandler({})).open(req, timeout=200) as r:
        return json.load(r)


def load(w):
    rows=json.loads((HERE/'index.json').read_text())
    for r in rows:
        k=r['lang']+'-'+str(r['index'])
        f=w/'news138'/(k+'.txt')
        if not f.exists():
            from research.meaning_studio.negatives import documents
            p=w.parent/'semantic/s75/wikinews.jsonl'
            s=next(s for i,_,s,_ in documents(p) if i==r['index'])
            f.write_text(s)
        s=f.read_text()
        assert digest(s)==r['sha256']
        yield k,s,r


def baseline(w,port):
    results={}
    for k,s,_ in load(w):
        t=time.monotonic()
        q=api(port,'hide',text=s,message='h')
        seconds=round(time.monotonic()-t,3)
        if q['ok']:
            assert api(port,'reveal',text=q['text']).get('message')=='h'
        results[k]=dict(seconds=seconds,ok=q['ok'],detail=q['detail'])
        print(k,results[k],flush=True)
    (HERE/'baseline.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')


def measure(w,port):
    results={}
    trials=[]
    mapping={}
    out=w/'packets138'
    out.mkdir(exist_ok=True)
    for k,s,r in load(w):
        row=results[k]={}
        # S138 froze prompt refusals before the S141 plural possessive fix.
        if r.get('skipped'):
            row.update(rejected='Проверьте парность кавычек исходного текста.')
            continue
        try:
            request=prompt(s)
            assert (w/'requests138'/(k+'.txt')).read_text()==request
            raw=(w/'answers138'/(k+'.json')).read_bytes()
            row.update(prompt=digest(request),answer=digest(raw))
            bank=proposals(s,raw)
        except (InvalidInput,Refusal) as e:
            row.update(rejected=str(e))
            print(k,row['rejected'],flush=True)
            continue
        row.update(total=bank.total,kept=len(bank.edits),trials=[])
        for m,n in CASES:
            t=time.monotonic()
            test=dict(message=m,protect_words=n,ok=False)
            try:
                packet=bank.write(m,protect_words=n)
                actual=read(packet.text)
                assert actual.message==m
                q=api(port,'reveal',text=packet.text)
                assert q['ok'] and q['message']==m and not q['corrected']
                uid=f'{k}-{m}-{n}'
                (out/(uid+'.json')).write_text(json.dumps(asdict(packet),ensure_ascii=False))
                code=digest('ee403'+uid)[:10]
                mapping[code]=uid
                trials.append(dict(code=code,source=s,result=packet.text,
                    changes=[[s[e.start:e.end],e.text] for e in packet.edits]))
                test.update(ok=True,method=actual.method,edits=len(packet.edits),
                            output=digest(packet.text),code=code)
            except (InvalidInput,Refusal) as e:
                test['reason']=str(e)
            test['seconds']=round(time.monotonic()-t,3)
            row['trials'].append(test)
        print(k,row['total'],row['kept'],[a.get('method') for a in row['trials']],flush=True)
    assert len(mapping)==len(trials)
    random.Random(13872).shuffle(trials)
    (w/'blind138').mkdir(exist_ok=True)
    review=''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in trials)
    (w/'blind138/inputs.jsonl').write_text(review)
    (w/'labels138.json').write_text(json.dumps(mapping,ensure_ascii=False))
    result=dict(review_sha256=digest(review),rows=results)
    (HERE/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    {'baseline':baseline,'measure':measure}[sys.argv[1]](Path(sys.argv[2]),int(sys.argv[3]))
