"""One fixed prompt per full article, without payload or requested capacity."""
from pathlib import Path
import json
import sys
from research.meaning_transfer_news.measure import digest
from research.meaning_studio.negatives import documents
from wassermark.meaning_provider import prompt, InvalidInput

HERE=Path(__file__).parent


def select(w,path):
    rows=[]
    source={i:(lang,s,n) for i,lang,s,n in documents(path)
            if lang in ('ru','en') and 680<=n<=1000 and len(s.splitlines())>=6}
    for i in sorted(source,key=lambda j:(j<7300,j)):
        lang,s,n=source[i]
        if sum(r['lang']==lang for r in rows)>=2:continue
        row=dict(index=i,lang=lang,words=n,sha256=digest(s))
        rows.append(row)
        key=f'{lang}-{i}'
        for folder in ['news141','requests141','answers141']:
            (w/folder).mkdir(exist_ok=True)
        (w/'news141'/(key+'.txt')).write_text(s)
        try:req=prompt(s)
        except InvalidInput as e:
            row['error']=str(e)
            continue
        row['prompt']=digest(req)
        (w/'requests141'/(key+'.txt')).write_text(req)
    links={i:[r['title'],r['url']] for i,r in enumerate(map(json.loads,path.open())) if i in {r['index'] for r in rows}}
    for r in rows:
        r.update(zip(('title','url'),links[r['index']]))
        print(r['index'],r['lang'],r['words'],r.get('error'),flush=True)
    (HERE/'index.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':select(*map(Path,sys.argv[1:]))
