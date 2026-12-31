"""Generate shuffled full pairs, dropping byte-identical duplicates."""
from pathlib import Path
import sys
import json
import random
from difflib import SequenceMatcher
from research.meaning_transfer_news.measure import digest
from research.meaning_studio.frozen import docs
from .measure import HERE


def generate(w):
    old=json.loads((HERE.parent/'meaning_teacher/web.json').read_text())
    new=json.loads((HERE/'result.json').read_text())['rows']
    sources={d['id']:d['text'] for d in docs(w)}
    tests={}
    labels=[]
    for group,rows in [('web140',old),('web146',new)]:
        for r in rows:
            key=r.get('id',r.get('name'))
            if key not in sources:continue
            long=(r.get('group')=='long' or r.get('paragraphs')==9)
            for t in r['trials']:
                m=t['message']
                if m not in (('да','036cf7c6aea61b1f') if long else ('h','да')):continue
                label=dict(group=group,paragraphs=9 if long else 4,id=key,message=m,code=None)
                labels.append(label)
                if not t['ok']:continue
                txt=(w/group/(key+'-'+m+'.txt')).read_text()
                assert digest(txt)==t.get('output',t.get('sha256'))
                s=sources[key]
                code=digest('fbc146'+key+txt)[:10]
                label['code']=code
                a,b=s.split(),txt.split()
                changes=[[' '.join(a[i:j]),' '.join(b[k:l])]
                    for kind,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if kind!='equal']
                pair=dict(code=code,source=s,result=txt,changes=changes)
                assert tests.setdefault(code,pair)==pair
    assert len(labels)==72
    order=list(tests.values())
    random.Random(88293).shuffle(order)
    review=''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in order)
    (w/'review146').mkdir(exist_ok=True)
    (w/'review146/inputs.jsonl').write_text(review)
    (HERE/'labels.json').write_text(json.dumps(dict(sha256=digest(review),labels=labels),ensure_ascii=False,indent=2)+'\n')
    print(len(order),len(labels),sum(len(q['changes']) for q in order))


if __name__=='__main__':generate(Path(sys.argv[1]))
