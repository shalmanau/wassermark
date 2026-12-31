"""One fixed production prompt per document, independent reading of final outputs."""
import json
from pathlib import Path
import random
import sys
import time
from research.meaning_length.bench import messages
from research.meaning_transfer_news.measure import api, digest
from wassermark.meaning_provider import proposals, read, InvalidInput, Refusal
from wassermark.meaning_text import words, WORD_RE
from .prepare import HERE


def inputs(w):
    rows=json.loads((HERE/'index.json').read_text())
    seen=json.loads((HERE.parent/'meaning_transfer_news/index.json').read_text())
    for item in rows+[next(r for r in seen if r.get('skipped'))]:
        name=item['lang']+'-'+str(item['index'])
        folder='news138' if item.get('skipped') else 'news141'
        s=(w/folder/(name+'.txt')).read_text()
        assert digest(s)==item['sha256']
        yield name,s,item


def perturb(s,kind):
    tok=list(WORD_RE.finditer(s))
    if kind=='bare':return ' '.join(words(s))
    for j in reversed([0,len(tok)//2,len(tok)-1] if kind=='three' else [kind]):
        m=tok[j]
        rep='случай' if m[0].lower()=='пример' else 'пример'
        s=s[:m.start()]+rep+s[m.end():]
    return s


def run(w,port):
    folder=w/'web141'
    folder.mkdir(exist_ok=True)
    records=[]
    review=[]
    for name,s,item in inputs(w):
        f=w/'answers141'/(name+'.json')
        if not f.exists():continue
        raw=f.read_text()
        prompt=api(port,'prompt',text=s)['prompt']
        assert prompt==(w/'requests141'/(name+'.txt')).read_text()
        if 'prompt' in item:assert digest(prompt)==item['prompt']
        row=dict(name=name,prompt=digest(prompt),response=digest(raw),
                 after_fix=bool(item.get('error') or item.get('skipped')),trials=[])
        records.append(row)
        try:
            bank=proposals(s,raw.encode())
            row.update(total=bank.total,kept=len(bank.edits),places=len({(e.start,e.end) for e in bank.edits}))
        except (InvalidInput,Refusal) as e:
            row.update(error=str(e))
            continue
        tests=['h','да'] if item.get('skipped') else [list(messages())[-5],'h','да']
        for msg in tests:
            t=time.monotonic()
            result=api(port,'hide',text=s,message=msg,proposals=raw,hex64=len(msg)==16)
            test=dict(message=msg,seconds=round(time.monotonic()-t,4),ok=result['ok'],detail=result['detail'])
            row['trials'].append(test)
            if not result['ok']:continue
            txt=result['text']
            uid=name+'-'+msg
            code=digest('fbcde141'+uid)[:10]
            assert api(port,'reveal',text=txt).get('message')==msg
            n=len(words(txt))
            trials={}
            for kind in (0,n//2,n-1,'bare','three'):
                alt=perturb(txt,kind)
                q=api(port,'reveal',text=alt)
                trials[str(kind)]='exact' if q.get('message')==msg else (
                    'wrong' if q['ok'] else 'tentative' if 'possible' in q else 'absent')
            outcome=read(txt)
            mode=outcome.method
            assert outcome.message==msg
            packet=bank.write(msg,protect_words=int(mode[-1]) if mode.startswith('E') else 0)
            assert packet.text==txt
            review.append(dict(code=code,source=s,result=txt,
                       changes=[[s[e.start:e.end],e.text] for e in packet.edits]))
            test.update(code=code,method=mode,edits=len(packet.edits),output=digest(txt),trials=trials)
            (folder/(uid+'.txt')).write_text(txt)
        print(name,row['total'],row['kept'],row['places'],[t.get('method') for t in row['trials']],flush=True)
    if len(records)<5:return
    random.Random(141347).shuffle(review)
    doc=''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in review)
    (w/'blind141').mkdir(exist_ok=True)
    (w/'blind141/inputs.jsonl').write_text(doc)
    report=dict(review=digest(doc),rows=records)
    (HERE/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
