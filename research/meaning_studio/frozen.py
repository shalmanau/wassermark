"""S106, held-out article excerpts. Run with the editor at commit 9f1ada7."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import sys
import time

from wassermark.meaning_app import CannotWrite
from wassermark.meaning_editor import Editor
from wassermark.meaning_protocol import read, Conflict, protected, choose
from wassermark.meaning_style import surface, contextual, guarded
from wassermark.meaning_text import Edit, SEED, WORD_RE, words, estimate

HERE=Path(__file__).parent
KEYS=(SEED,SEED+b'/1',SEED+b'/2')
PAYLOADS=('h','я','hu','да','Сова','6wYqT2Zp','036cf7c6aea61b1f')


def docs(w):
    for split in ('test','testlong'):
        originals=json.loads((w/(split+'.json')).read_text())
        index=json.loads((HERE/(split+'.json')).read_text())
        for row,reference in zip(originals,index,strict=True):
            assert reference=={k:v for k,v in row.items() if k!='text'}
            assert sha256(row['text'].encode()).hexdigest()==row['sha256']
            yield row


def verify(text,msg,key):
    result=read(text,key=key)
    if not result:return 'absent'
    if isinstance(result,Conflict):return 'conflict'
    if result.message!=msg:return 'other?' if result.tentative else 'other'
    return 'right?' if result.tentative else 'right'


def perturbations(text,edits):
    tokens=list(WORD_RE.finditer(text))
    indices=[0,len(tokens)//2,len(tokens)-1]
    shift=0
    for e in edits:
        a=e.start+shift
        b=a+len(e.text)
        indices.append(next(i for i,m in enumerate(tokens) if a<=m.start()<b))
        shift+=len(e.text)-(e.end-e.start)
    for i in indices:
        m=tokens[i]
        replacement='случай' if m.group().lower()=='пример' else 'пример'
        yield text[:m.start()]+replacement+text[m.end():]


def check(q,msg,key,attacks):
    if not q:return None
    t=time.monotonic()
    value=read(q.text,key=key)
    seconds=time.monotonic()-t
    assert value and not isinstance(value,Conflict) and value.message==msg and not value.corrected and q.edits
    summary=dict(mode=value.method,short=value.tentative,edits=len(q.edits),
                 sha256=sha256(q.text.encode()).hexdigest(),kinds=Counter(e.kind for e in q.edits))
    if attacks:
        trial=[verify(s,msg,key) for s in perturbations(q.text,q.edits)]
        summary.update(retyped=verify(' '.join(q.text.upper().replace('Ё','Е').split()),msg,key),
                       bare=verify(' '.join(words(q.text)),msg,key),
                       random_positions=trial[:3],edited_positions=dict(Counter(trial[3:])),read_s=round(seconds,5))
    return summary


def collect(w,folder,destination):
    folder.mkdir(exist_ok=True,parents=True)
    ed=Editor(w/'runtime',threads=1)
    results=[]
    for row in docs(w):
        s=row['text']
        name=row['id']
        path=folder/(name+'.json')
        if path.exists():
            results.append(json.loads(path.read_text())['metrics'])
            continue
        t=time.monotonic()
        events=[]
        try:
            q=ed.hide(s,'h',progress=lambda step: events.append([step,round(time.monotonic()-t,3)]))
            failure=None
        except CannotWrite as exc:
            failure=str(exc)
            q=None
        elapsed=time.monotonic()-t
        actual=check(q,'h',SEED,True)
        start=time.monotonic()
        base=surface(s,ed.fast_edits(s,start+ed.seconds))
        proposals=ed.inspect(s,deadline=start+ed.seconds,include_grammar=False,practical=True,style=True)
        extra=contextual(s,proposals,ed.load())
        ed.load().graph.parse.cache_clear()
        record=dict(id=name,words=row['words'],actual=actual,failure=failure,seconds=round(elapsed,3),
                    events=events,lab_seconds=round(time.monotonic()-start,3),
                    base=len(base),extra=len(extra),bound=round(estimate(s,base+extra),3))
        data=dict(metrics=record,base=list(map(asdict,base)),extra=list(map(asdict,extra)),
                  packet=asdict(q) if q else None)
        path.write_text(json.dumps(data,ensure_ascii=False))
        results.append(record)
        destination.write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
        print(name,row['words'],record['bound'],record['seconds'],record['lab_seconds'],actual and actual['mode'],flush=True)
    destination.write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')


def measure(w,folder,output):
    summary=[]
    for row in docs(w):
        s=row['text']
        name=row['id']
        path=folder/(name+'.json')
        if not path.exists():continue
        info=json.loads(path.read_text())
        base=[Edit(**e) for e in info['base']]
        extra=[Edit(**e) for e in info['extra']]
        data=dict(id=name,counts=Counter(e.kind for e in base+extra),cases={})
        for label,bank in (('grammar',base),('both',base+extra)):
            measurements=[]
            for j,key in enumerate(KEYS):
                for mail in (PAYLOADS if not j else PAYLOADS[:2]):
                    for short in ((False,True) if len(mail)==1 else (False,)):
                        def attempt(opts):
                            return protected(s,mail,opts,key=key) or choose(s,mail,opts,key=key,short=short)
                        q=guarded(s,bank,attempt)
                        record=check(q,mail,key,j==0 and label=='both')
                        if q and not j and label=='both':
                            (folder/f'{name}-{mail}-{int(short)}.json').write_text(json.dumps(asdict(q),ensure_ascii=False))
                        measurements.append(dict(key=j,message=mail,weak=short,result=record))
            data['cases'][label]=measurements
        summary.append(data)
        print(name,''.join(c['result']['mode'] if c['result'] else '-' for c in measurements),flush=True)
        output.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    mode,w=sys.argv[1:]
    w=Path(w)
    if mode=='collect':collect(w,w/'s106',HERE/'actual.json')
    if mode=='measure':measure(w,w/'s106',HERE/'ablation.json')
