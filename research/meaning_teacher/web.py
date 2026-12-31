"""Public S140 end-to-end trials. The HTTP API is the only access to the reader."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

from research.meaning_length.bench import messages
from research.meaning_transfer_news.measure import api, digest, load
from research.meaning_studio.frozen import docs
from wassermark.meaning_text import words
HERE=Path(__file__).parent


def inputs(w):
    for row in docs(w):
        article=row['id']
        group='long' if row['paragraphs']==9 else 'short'
        edits=w/('teacher-long' if group=='long' else 'teacher')/(article+'.json')
        yield group,article,row['text'],edits
    for article,s,meta in load(w):
        yield 'news',article,s,None if meta.get('skipped') else w/'answers138'/(article+'.json')


def test(w,port,reader):
    result=[]
    path=w/'web140'
    path.mkdir(exist_ok=True)
    for group,article,s,edits in inputs(w):
        prompt=api(port,'prompt',text=s)
        row=dict(group=group,id=article,source=digest(s),trials=[])
        result.append(row)
        if edits is None:
            row['error']='Проверьте парность кавычек исходного текста.'
            continue
        if not prompt['ok']:
            row['error']=prompt['detail']
            print(article,row['error'],flush=True)
            continue
        if group=='news':
            assert prompt['prompt']==(w/'requests138'/(article+'.txt')).read_text()
        raw=edits.read_text()
        row['edits']=digest(raw)
        for msg in ['h','да']+(list(messages())[-5:] if group=='long' else []):
            t=time.monotonic()
            q=api(port,'hide',text=s,proposals=raw,message=msg,hex64=len(msg)==16)
            test=dict(message=msg,ok=q['ok'],detail=q['detail'],seconds=round(time.monotonic()-t,4))
            row['trials'].append(test)
            if not q['ok']:continue
            txt=q['text']
            assert s!=txt and words(s)!=words(txt) and 'message' not in q
            check=api(reader,'reveal',text=txt)
            assert check['ok'] and check['message']==msg and not check['corrected']
            test['sha256']=digest(txt)
            (path/f'{article}-{msg}.txt').write_text(txt)
            flat=list(words(txt))
            for n,i in enumerate((0,len(flat)//2,len(flat)-1),1):
                flat[i]='вариант' if flat[i]!='вариант' else 'пример'
                check=api(reader,'reveal',text=' '.join(flat))
                test[f'bare_{n}']=check.get('message')==msg
                if 'трёх слов' in q['detail']:assert test[f'bare_{n}']
        print(article,[(t['message'],t['ok'],t.get('bare_3')) for t in row['trials']],flush=True)
    (HERE/'web.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':test(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
