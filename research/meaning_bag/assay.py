"""Use identical licensed excerpts and unchanged edits. Only the writer sees alternatives."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import sys
import time
from dataclasses import asdict

from wassermark.meaning_text import Edit,words
from wassermark.meaning_protocol import read
from wassermark.meaning_sparse import Found
from research.meaning_teacher.evaluate import docs,valid
from .code import Bag

HERE=Path(__file__).parent
MAIL=('h','да','Сова','036cf7c6aea61b1f')


def variants(text,t):
    v=list(words(text))
    n=len(v)
    yield 'bare',' '.join(v)
    yield 'reordered',' '.join(v[::-1])
    for j in range(3):
        q=v.copy()
        for i in range(t//2):
            k=(n*i//(t//2)+j*7)%n
            q[k]='пример' if q[k]!='пример' else 'вариант'
        yield 'replace'+str(j),' '.join(q)
    yield 'lost',' '.join(v[t:])
    yield 'added',' '.join(['пример']*t+v)


def run(w):
    output=w/'bag'
    output.mkdir(exist_ok=True)
    data=[]
    for doc in docs(w):
        name=doc['id']
        s=doc['text']
        long=doc['paragraphs']==9
        file=w/('teacher-long' if long else 'teacher')/(name+'.json')
        if not file.exists():continue
        sha=sha256(file.read_bytes()).hexdigest()
        status=output/(name+'.json')
        if status.exists() and json.loads(status.read_text())['sha']==sha:
            data.append(json.loads(status.read_text()))
            continue
        choices=[e for e in map(lambda x:Edit(**x),json.loads(file.read_text())) if valid(s,e)]
        record=dict(id=name,sha=sha,long=long,trials=[])
        for errors in (2,4,6):
            codec=Bag(errors)
            for msg in MAIL:
                t=time.monotonic()
                report,q=codec.write(s,choices,msg)
                elapsed=time.monotonic()-t
                report.update(t=errors,message=msg,seconds=round(elapsed,4),success=bool(q))
                if q:
                    report.update(changes=len(q.edits),digest=sha256(q.text.encode()).hexdigest(),
                                  checks={},shadow={})
                    (output/(name+'-'+str(errors)+'-'+msg+'.json')).write_text(json.dumps(asdict(q),ensure_ascii=False))
                    for attack,text in [('clean',q.text),*variants(q.text,errors)]:
                        mark=codec.read(text)
                        assert mark and mark.message==msg
                        report['checks'][attack]=mark.flips
                        prior=read(text)
                        if prior:report['shadow'][attack]=(prior.method if isinstance(prior,Found) else 'conflict')
                path=w/('long-packets' if long else 'teacher-packets')/(name+'-'+msg+'.json')
                if path.exists():
                    old=json.loads(path.read_text())['text']
                    report['base']={k:isinstance(found:=read(text),Found) and found.message==msg
                                    for k,text in variants(old,errors)}
                record['trials'].append(report)
        data.append(record)
        status.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        print(name,[(t['t'],t['message']) for t in record['trials'] if t['success']],flush=True)
        (HERE/'result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    (HERE/'result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]))
