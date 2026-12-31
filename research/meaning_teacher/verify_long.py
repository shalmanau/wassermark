"""Reconcile blind quality labels and repeat the S132 trial via the CLI adapter."""
import csv
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import random
from dataclasses import asdict
import time
import sys
from research.meaning_length.bench import messages
from research.meaning_transfer_news.measure import api
from wassermark.meaning_provider import proposals, read, InvalidInput, Refusal
from wassermark.meaning_text import WORD_RE

HERE=Path(__file__).parent


def digest(s):return sha256(s.encode()).hexdigest()


def grade(w):
    protocol=[]
    mapping={}
    for r in json.loads((w/'testlong.json').read_text()):
        s=r['text']
        files=[*(w/'boundary').glob(r['id']+'-????????????????.json'),*(w/'bag').glob(r['id']+'-6-да.json')]
        for p in sorted(files):
            uid=p.parent.name+'/'+p.name
            d=json.loads(p.read_text())
            code=digest('gx567'+uid)[:8]
            mapping[code]=uid
            protocol.append(dict(code=code,source=s,result=d['text'],changes=[
                [s[e['start']:e['end']],e['text']] for e in d['edits']]))
    random.Random(6135).shuffle(protocol)
    review=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in protocol)
    rows=list(csv.DictReader((HERE/'long_ratings.tsv').open(),delimiter='\t'))
    assert [r['code'] for r in rows]==[x['code'] for x in protocol] and len(rows)==len(mapping)==35
    result=dict(review_sha256=digest(review),codes=mapping)
    for name in ['boundary','bag']:
        records=[r for r in rows if mapping[r['code']].startswith(name+'/')]
        result[name]=dict(count=len(records),**{k:dict(Counter(r[k] for r in records)) for k in ('meaning','grammar','style')})
        print(name,result[name])
    (HERE/'long_quality.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


def cases(w,port):
    folder=w/'cli132'
    folder.mkdir(exist_ok=True)
    records=[]
    for r in json.loads((w/'testlong.json').read_text()):
        name,s=r['id'],r['text']
        raw=(w/'teacher-long'/(name+'.json')).read_bytes()
        row=dict(id=name,bank=sha256(raw).hexdigest(),trials=[])
        records.append(row)
        try:
            bank=proposals(s,raw)
        except (InvalidInput,Refusal) as e:
            row['error']=str(e)
            continue
        row.update(kept=len(bank.edits),offered=bank.total)
        for msg,protect in [(x,0) for x in list(messages())[-5:]]+[('да',3)]:
            check=dict(payload=msg,protect_words=protect,ok=False)
            row['trials'].append(check)
            t=time.monotonic()
            try:
                packet=bank.write(msg,protect_words=protect)
                check.update(seconds=round(time.monotonic()-t,4))
                path=folder/(name+'-'+msg+'.json')
                path.write_text(json.dumps(asdict(packet),ensure_ascii=False))
                txt=packet.text
                hit=read(txt)
                assert hit.message==msg
                tests=[txt,' '.join(txt.upper().replace('Ё','Е').split())]
                matches=list(WORD_RE.finditer(txt))
                for i in [3,len(matches)//2,len(matches)-4]:
                    m=matches[i]
                    other='наблюдение' if m[0]!='наблюдение' else 'пример'
                    tests.append(txt[:m.start()]+other+txt[m.end():])
                found=[api(port,'reveal',text=q) for q in tests]
                assert all(q.get('message')==msg for q in found[:2])
                check.update(ok=True,method=hit.method,edits=len(packet.edits),
                             output=digest(txt),single=[q.get('message')==msg for q in found[2:]])
            except (InvalidInput,Refusal) as e:check['error']=str(e)
            print(name,msg,check.get('method'),check.get('edits'),check.get('seconds'),flush=True)
    (HERE/'cli_long.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    grade(Path(sys.argv[1]))
    if len(sys.argv)>2:cases(Path(sys.argv[1]),int(sys.argv[2]))
