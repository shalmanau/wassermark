"""Reconcile the strict candidates and diagnostic superset with one blinded audit."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from .evaluate import Edit, HERE, SEED, estimate, send


def run(w):
    dev={d['id']:d['text'] for d in json.loads((w/'dev.json').read_text())}
    full=w/'patch124b'
    sample=json.loads((full/'private.json').read_text())
    with (HERE/'ratings.tsv').open() as f:
        labels=list(csv.DictReader(f,delimiter='\t'))
    assert [int(r['id']) for r in labels]==list(range(len(sample['subset'])))
    scores={uid:tuple(int(r[k]) for k in ('facts','grammar','style'))
            for r,uid in zip(labels,sample['subset'],strict=True)}
    output={}
    for path,filename in [(w/'patch124','technical'),(full,'diagnostic')]:
        meta=json.loads((HERE/(filename+'.json')).read_text())
        assert sha256((path/'blind.jsonl').read_bytes()).hexdigest()==meta['sha256']
        data=json.loads((path/'private.json').read_text())
        assert data['refs'].keys()<=scores.keys()
        def valid(uid):return all(scores[uid])
        ranked=Counter()
        for uid,tasks in data['pool'].items():
            ranked[len(set(tasks)),valid(uid)]+=1
        approved={uid for uid in data['refs'] if valid(uid)}
        header=dict(all=len(data['refs']),accepted=len(approved),
                    metrics=[sum(scores[uid][j] for uid in data['refs']) for j in range(3)],
                    agreement={str(n):[ranked[n,False],ranked[n,True]] for n in range(1,5)})
        docs=[]
        for name,text in dev.items():
            items={uid:Edit(**r['edit']) for uid,r in data['refs'].items() if r['doc']==name}
            doc={'id':name}
            for mode in ('all','at_least_two','approved'):
                filtered={uid:e for uid,e in items.items() if mode=='all' or
                         (mode=='approved' and uid in approved) or
                         (mode=='at_least_two' and len(set(data['pool'][uid]))>=2)}
                bank=list(filtered.values())
                out=send(text,bank,'h',SEED)
                used=[uid for uid,e in filtered.items() if out and e in out.edits]
                doc[mode]=dict(n=len(bank),bound=round(estimate(text,bank),3),
                       exact=bool(out),used=len(used),rejected=sum(uid not in approved for uid in used))
            docs.append(doc)
        output[filename]=dict(**header,documents=docs)
        print(filename,header,[sum(r[k]['exact'] for r in docs) for k in ('all','at_least_two','approved')],
              [(d['all']['used'],d['all']['rejected'],d['approved']['bound']) for d in docs])
    (HERE/'quality.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]))
