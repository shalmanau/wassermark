"""One proposal bank per prose document; no edits generated from the message."""
import json
from pathlib import Path
import random
import sys
import time

from research.meaning_transfer_news.measure import api, digest
from research.meaning_studio.frozen import docs
from research.meaning_transfer_long.measure import inputs, perturb
from wassermark.meaning_text import WORD_RE, width_for
from wassermark.meaning_provider import read

HERE=Path(__file__).parent
MSG=['7','я','ок','маяк','Привет','не сейчас','кофе в пять','🙂','А7 2','#r4!zQ18',
     'abcdefghijklmnop','0123456789abcdef0123456789abcdef']


def dataset(w):
    for d in docs(w):
        long=d['paragraphs']==9
        yield d['id'],'long' if long else 'short',d['text'],w/('teacher-long' if long else 'teacher')/(d['id']+'.json')
    for name,s,item in inputs(w):
        if not item.get('skipped'):
            yield name,'news',s,w/'answers141'/(name+'.json')


def test(w,port):
    folder=w/'web147'
    folder.mkdir(exist_ok=True)
    records=[]
    rng=random.Random(147463)
    for name,group,s,p in dataset(w):
        raw=p.read_text()
        row=dict(id=name,group=group,source=digest(s),edits=digest(raw),results=[])
        records.append(row)
        values=MSG+([f'{rng.getrandbits(64):016x}' for _ in range(8)] if group!='short' else [])
        for i,msg in enumerate(values):
            file=folder/(name+'-'+str(i)+'.json')
            if file.exists():
                old=json.loads(file.read_text())
                assert old['input']==digest(s+raw+msg)
                row['results'].append(old['result'])
                continue
            n=len(msg.encode())*8
            options={'hex64':True} if i>=len(MSG) else {'max_bits':next(v for v in (8,16,32,64,128,256,512,768) if v>=n)}
            t=time.monotonic()
            q=api(port,'hide',text=s,proposals=raw,message=msg,**options)
            item=dict(msg=msg,random=i>=len(MSG),bits=64 if i>=len(MSG) else n,required=width_for(msg),
                      ok=q['ok'],seconds=round(time.monotonic()-t,4))
            if q['ok']:
                text=q['text']
                assert api(port,'reveal',text=text).get('message')==msg
                item.update(output=digest(text),method=read(text).method)
                if i<len(MSG):
                    alt=' '.join(text.upper().replace('Ё','Е').split())
                    item['typed']=api(port,'reveal',text=alt).get('message')==msg
                else:
                    alt=perturb(text,len(WORD_RE.findall(text))//2)
                    r=api(port,'reveal',text=alt)
                    item['single']='right' if r.get('message')==msg else (
                                     'wrong' if r['ok'] else 'tentative' if 'possible' in r else 'none')
                (folder/(name+'-'+str(i)+'.txt')).write_text(text)
            else:item['reason']=q['detail']
            row['results'].append(item)
            file.write_text(json.dumps(dict(input=digest(s+raw+msg),result=item),ensure_ascii=False))
        print(name,group,[t.get('method','-') for t in row['results']],flush=True)
    assert sum(len(row['results']) for row in records)==344
    (HERE/'result.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':test(Path(sys.argv[1]),int(sys.argv[2]))
