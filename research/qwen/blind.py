"""Hide family labels for a qualitative audit. Never infer authorship from this."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def reorder(root,seed=411009):
    entries=[]
    for path in sorted(root.glob('*.jsonl')):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            entries.append((path.stem,r))
    if len(entries)!=48 or len({row['source'] for name,row in entries})!=24:
        raise ValueError('expected two model outputs for each of 24 questions')
    rng=np.random.default_rng(seed)
    return [entries[i] for i in rng.permutation(len(entries))]


def questions(rows):
    for i,(_,r) in enumerate(rows):
        answer=' '.join(r['completion'].split())
        print(i+1,r['prompt'],'[',r['answer'],']',answer)


def summarize(rows,ratings):
    if len(rows)!=len(ratings):
        raise ValueError('one rating per hidden completion required')
    count={}
    out=[]
    for i,((family,row),record) in enumerate(zip(rows,ratings,strict=True)):
        if record['id']!=i+1 or record['score'] not in (0,1,2,'u'):
            raise ValueError('unmatched rating')
        counts=count.setdefault(family,dict.fromkeys('012u',0))
        counts[str(record['score'])]+=1
        check=hashlib.sha256(row['completion'].encode()).hexdigest()
        out.append(dict(**record,model=family,source=row['source'],completion_sha256=check))
    return {'counts':count,'decisions':out}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--ratings',type=Path)
    p.add_argument('--seed',type=int,default=411009)
    args=p.parse_args()
    items=reorder(args.root,args.seed)
    if args.ratings:
        print(json.dumps(summarize(items,json.loads(args.ratings.read_text())),indent=2,ensure_ascii=False))
    else:
        questions(items)
