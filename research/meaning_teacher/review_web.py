"""Blind review of final site variants rather than editor proposals."""
import csv
import json
from pathlib import Path
import random
import sys
from difflib import SequenceMatcher
from research.meaning_transfer_news.measure import digest
from .web import inputs, HERE


def review(w):
    rows=json.loads((HERE/'web.json').read_text())
    source={name:s for group,name,s,_ in inputs(w)}
    trials=[]
    labels={}
    for row in rows:
        if row['group']=='news':continue
        for t in row['trials']:
            if not t['ok']:continue
            if row['group']=='long' and t['message'] not in ('да','036cf7c6aea61b1f'):continue
            name=row['id']+'-'+t['message']
            txt=(w/'web140'/(name+'.txt')).read_text()
            assert digest(txt)==t['sha256']
            a=source[row['id']]
            left,right=a.split(),txt.split()
            changes=[[' '.join(left[i:j]),' '.join(right[k:l])]
                     for kind,i,j,k,l in SequenceMatcher(None,left,right,autojunk=False).get_opcodes() if kind!='equal']
            code=digest('abdc-140'+name)[:9]
            labels[code]=name
            trials.append(dict(code=code,source=a,result=txt,changes=changes))
    random.Random(353480).shuffle(trials)
    review=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in trials)
    (w/'blind140').mkdir(exist_ok=True)
    (w/'blind140/inputs.jsonl').write_text(review)
    (HERE/'web_labels.json').write_text(json.dumps(dict(sha256=digest(review),codes=labels),ensure_ascii=False,indent=2)+'\n')
    print(len(labels),sum(len(s['changes']) for s in trials),digest(review))


if __name__=='__main__':review(Path(sys.argv[1]))
