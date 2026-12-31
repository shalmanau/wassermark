"""Use an independent list of accepted edits before the usual blind writer."""
from pathlib import Path
import sys
import json
import random

from research.meaning_transfer_news.measure import api, digest
from research.meaning_studio.frozen import docs
from research.meaning_length.bench import messages
from wassermark.meaning_provider import proposals, read
from wassermark.meaning_text import WORD_RE

HERE=Path(__file__).parent


def run(w,port):
    folder=w/'web146'
    folder.mkdir(exist_ok=True)
    records=[]
    review=[]
    approved={}
    for doc in docs(w):
        s,name=doc['text'],doc['id']
        p=w/'approve146'/(name+'.json')
        if not p.exists():continue
        indices=json.loads(p.read_text())
        long=doc['paragraphs']==9
        candidates=json.loads((w/('teacher-long' if long else 'teacher')/(name+'.json')).read_text())
        assert len(indices)==len(set(indices)) and all(type(i) is int and 0<=i<len(candidates) for i in indices)
        approved[name]=sorted(indices)
        edits=[candidates[i] for i in sorted(indices)]
        raw=json.dumps(edits,ensure_ascii=False)
        bank=proposals(s,raw.encode())
        row=dict(name=name,paragraphs=doc['paragraphs'],total=len(candidates),
                 allowed=len(edits),valid=len(bank.edits),trials=[])
        records.append(row)
        for msg in ['h','да']+([list(messages())[-5]] if long else []):
            result=api(port,'hide',text=s,proposals=raw,message=msg,hex64=len(msg)==16)
            test=dict(message=msg,ok=result['ok'],detail=result['detail'])
            row['trials'].append(test)
            if not result['ok']:continue
            txt=result['text']
            uid=name+'-'+msg
            code=digest('a46d6e'+uid)[:10]
            assert api(port,'reveal',text=txt).get('message')==msg
            tokens=list(WORD_RE.finditer(txt))
            trials=[]
            for j in (0,len(tokens)//2,len(tokens)-1):
                m=tokens[j]
                rep='случай' if m[0].lower()=='пример' else 'пример'
                q=api(port,'reveal',text=txt[:m.start()]+rep+txt[m.end():])
                trials.append(q.get('message')==msg)
            hit=read(txt)
            mode=hit.method
            assert hit.message==msg
            packet=bank.write(msg,protect_words=int(mode[-1]) if mode.startswith('E') else 0)
            assert packet.text==txt
            review.append(dict(code=code,source=s,result=txt,
                       changes=[[s[e.start:e.end],e.text] for e in packet.edits]))
            test.update(code=code,method=mode,edits=len(packet.edits),output=digest(txt),single=trials)
            (folder/(uid+'.txt')).write_text(txt)
        print(name,len(edits),len(bank.edits),[t.get('method') for t in row['trials']],flush=True)
    if len(records)<18:return
    random.Random(199461).shuffle(review)
    doc=''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in review)
    (w/'blind146').mkdir(exist_ok=True)
    (w/'blind146/inputs.jsonl').write_text(doc)
    report=dict(review=digest(doc),rows=records,approved=approved)
    (HERE/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
