"""Per-span replacement study, preserving a separate anonymous assessment set."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import random
import re
import sys
from dataclasses import asdict

from wassermark.meaning_editor import sentences,local_edit
from wassermark.meaning_text import Edit,SEED,estimate,words
from research.meaning_teacher.evaluate import send
from .pack import tasks,SPLIT

HERE=Path(__file__).parent


def models(s,at,a,b,d):
    L=d['text'].strip().split('|')
    if d['capped']:L=L[:-1]
    for v in L[:2]:
        alt=v.strip()
        if alt.startswith('[') and alt.endswith(']'):alt=alt[1:-1]
        if not re.fullmatch('[А-ЯЁа-яё][а-яё -]*[а-яё]|[а-яё]',alt):continue
        if not 1<=len(words(alt))<=7 or '  ' in alt:continue
        if s[a].isupper()!=alt[0].isupper():continue
        t=s[:a]+alt+s[b:]
        e=local_edit(s,t,at,'span',1)
        if e and e.start>=at+a and e.end<=at+b:
            # Keep complete model spans, even when both share one subword.
            yield Edit(at+a,at+b,alt,1,'model'),t


def digest(s):return sha256(s.encode()).hexdigest()


def analyze(w,folder,split,output):
    data=w/'dev.json'
    expected={r['id']:r for r in tasks(data,folder,split)}
    root=w/('target-'+split)
    raw=root/'rewrites'
    rows=list(map(json.loads,(raw/'outputs.jsonl').read_text().splitlines()))
    if len(rows)!=len(expected) or {r['id'] for r in rows}!=expected.keys():raise ValueError('missing rows')
    docs=[json.loads(data.read_text())[i] for i in SPLIT[split]]
    sets={}
    refs={}
    for row in docs:
        s=row['text']
        name=row['id']
        source=dict(sentences(s))
        options={}
        for d in sorted(rows,key=lambda r:r['id']):
            article,offset,start,end,tag=d['id'].split('/')
            if article!=name:continue
            at,a,b=map(int,(offset,start,end))
            phrase=source[at]
            for e,t in models(phrase,at,a,b,d):
                uid=digest(article+'\n'+str(at)+'\n'+t)[:16]
                if uid in options:continue
                options[uid]=e
                refs[uid]=dict(doc=name,s=phrase,t=t,tag=tag,edit=asdict(e))
        q=send(s,list(options.values()),'h',SEED)
        selected=[uid for uid,e in options.items() if q and e in q.edits]
        sets[name]=dict(count=len(options),positions=len(set((e.start,e.end) for e in options.values())),
                    bound=round(estimate(s,list(options.values())),3),success=bool(q),
                    selected=len(selected),protected=q.protected if q else False)
        print(name,sets[name],flush=True)
        for uid in selected:refs[uid]['selected']=True
    keys=list(refs)
    random.Random(131).shuffle(keys)
    subset=[k for k in keys if refs[k].get('selected')]+[k for k in keys if not refs[k].get('selected')][:300]
    random.Random(410).shuffle(subset)
    with (root/'blind.jsonl').open('w') as stream:
        for i,k in enumerate(subset):
            r=refs[k]
            print(json.dumps(dict(id=i,before=r['s'],after=r['t']),ensure_ascii=False),file=stream)
    (root/'private.json').write_text(json.dumps(dict(refs=refs,subset=subset),ensure_ascii=False))
    result=dict(n=len(rows),capped=sum(r['capped'] for r in rows),size=len(subset),docs=sets,
            audit=sha256((root/'blind.jsonl').read_bytes()).hexdigest(),
            model=json.loads((raw/'run.json').read_text()))
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':analyze(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],HERE/(sys.argv[3]+'.json'))
