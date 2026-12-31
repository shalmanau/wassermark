"""Generate exact CLI prompts from a fixed public multilingual corpus."""
from pathlib import Path
import json
from hashlib import sha256
import sys
from research.meaning_studio.negatives import documents
from wassermark.meaning_provider import prompt,InvalidInput,Refusal

HERE=Path(__file__).parent


def select(w,path):
    source={i:(lang,s,n) for i,lang,s,n in documents(path)
            if lang in ('ru','en') and 250<=n<=430 and len(s.splitlines())>=4}
    # Published index also records historical prompt refusals.
    frozen=HERE/'index.json'
    skipped={r['sha256'] for r in json.loads(frozen.read_text()) if r.get('skipped')} if frozen.exists() else set()
    rows=[]
    for i in sorted(source,key=lambda j:(j<6800,j)):
        lang,s,n=source[i]
        if sum(r['lang']==lang for r in rows)>=4:continue
        row=dict(index=i,lang=lang,words=n,sha256=sha256(s.encode()).hexdigest())
        rows.append(row)
        if row['sha256'] in skipped:
            row['skipped']=True
            continue
        try:req=prompt(s)
        except (InvalidInput,Refusal):
            row['skipped']=True
            continue
        key=f'{lang}-{i}'
        for folder,value in [('requests138',req),('news138',s)]:
            (w/folder).mkdir(exist_ok=True)
            (w/folder/(key+'.txt')).write_text(value)
        print(i,lang,n,flush=True)
    links={i:[r['title'],r['url']] for i,r in enumerate(map(json.loads,path.open())) if i in {r['index'] for r in rows}}
    for r in rows:r.update(zip(('title','url'),links[r['index']]))
    (HERE/'index.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':select(*map(Path,sys.argv[1:]))
