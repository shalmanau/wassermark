"""Blind read after a separately chosen contextual edit and light copyediting."""
from collections import Counter
import csv
from math import comb
from pathlib import Path
import json
from statistics import median
import sys
from research.meaning_transfer_news.measure import api
from wassermark.meaning_text import words, Edit, apply
from .prepare import HERE,hashdoc


def distance(a,b):
    # Unit-cost insert, delete or substitute on normalized words.
    if len(a)==len(b) and sum(x!=y for x,y in zip(a,b))==1:return 1
    row=list(range(len(b)+1))
    for j,c in enumerate(a):
        prev,row=row,[j+1]
        for i,d in enumerate(b):
            row.append(min(row[i]+1,prev[i+1]+1,prev[i]+(c!=d)))
    return row[-1]


def edit(text,changes):
    edits=[]
    for old,new in changes:
        assert old and old!=new and text.count(old)==1
        i=text.index(old)
        edits.append(Edit(i,i+len(old),new))
    return apply(text,edits)


def load(path):return json.loads(path.read_text())


def score(work,port):
    data=work/'news151'
    index=load(HERE/'index.json')
    lines=(data/'inputs.jsonl').read_text()
    assert hashdoc(lines)==index['sha256']
    labels=HERE.parent/'meaning_referee'
    lookup={r['code']:r for r in load(labels/'labels.json')['labels'] if r['group']=='web146' and r['code']}
    modes={(r['name'],t['message']):t for r in load(labels/'result.json')['rows']
           for t in r['trials'] if t['ok']}
    scores={r['code']:r for r in csv.DictReader((labels/'ratings.tsv').read_text().splitlines(),delimiter='\t')}
    refs=(HERE/'edits.jsonl').read_text().splitlines()
    rows=[]
    for line,patch in zip(lines.splitlines(),refs,strict=True):
        doc,updates=map(json.loads,(line,patch))
        code=doc['code']
        assert code==updates['code']
        old=index['codes'][code]
        label=lookup[old]
        msg=label['message']
        task=modes[label['id'],msg]
        assert task['output']==hashdoc(doc['text'])
        r=dict(code=code,id=label['id'],message=msg,method=task['method'],
               clean=all(scores[old][k]=='0' for k in ('meaning','grammar','style')))
        for key in ('single','free'):
            s=edit(doc['text'],updates[key])
            d=distance(words(s),words(doc['text']))
            if key=='single':assert d==1 and len(words(s))==len(words(doc['text'])),code
            result=api(port,'reveal',text=s)
            status=('exact' if result.get('message')==msg else 'wrong' if result['ok']
                    else 'tentative' if 'possible'in result else 'absent')
            r[key]=dict(distance=d,status=status,sha256=hashdoc(s),corrected=result.get('corrected',False))
            (data/(code+'-'+key+'.txt')).write_text(s)
        rows.append(r)
    assert len(rows)==len(lookup)==33
    stats={}
    subsets={'all':rows,'protected':[r for r in rows if r['method']!='B'],
             'clean':[r for r in rows if r['clean']]}
    for method in sorted({r['method'] for r in rows}):
        subsets[method]=[r for r in rows if r['method']==method]
    for name,group in subsets.items():
        stats[name]=dict(n=len(group))
        for key in ('single','free'):
            dist=[r[key]['distance'] for r in group]
            stats[name][key]=dict(Counter(r[key]['status'] for r in group),
                distance=[min(dist),median(dist),max(dist)])
    changes=Counter()
    for r in rows:
        changes[r['id']]+=(r['single']['status']=='exact')-(r['free']['status']=='exact')
    gain=sum(v>0 for v in changes.values())
    loss=sum(v<0 for v in changes.values())
    n=gain+loss
    probability=min(1.,sum(comb(n,k) for k in range(min(gain,loss)+1))*2/2**n)
    stats['per_document']=dict(single=gain,free=loss,tie=len(changes)-n,sign_p=probability)
    print(json.dumps(stats))
    print('clean and read:',[(r['id'],r['message'],r['code'],r['method']) for r in rows
            if r['clean'] and r['free']['status']=='exact'])
    (HERE/'result.json').write_text(json.dumps(dict(summary=stats,rows=rows),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':score(Path(sys.argv[1]),int(sys.argv[2]))
