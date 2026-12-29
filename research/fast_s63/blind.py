"""S63-B blind review packet. No display of arm, ID, count, lengths or generation log."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from .archive import digest, jobs, SOURCE

HERE=Path(__file__).parent


def items(out,ref):
    files=json.loads((out/'run.json').read_bytes())['files']
    if len(files)!=16:
        raise ValueError('incomplete CPU series')
    old=ref/'fast.jsonl'
    if digest(old)!=json.loads((SOURCE/'audit_fastcpu.json').read_bytes())['files'][old.name]:
        raise ValueError('changed original')
    originals=list(map(json.loads,old.read_bytes().splitlines()))[:4]
    records=[]
    for job,orig in zip(jobs()[:4],originals,strict=True):
        if job['id']!=orig['id']:
            raise ValueError("wrong ordering")
        for arm in "ABC":
            key=arm+'-'+job['id']
            if arm=='A':
                text=orig['text']
            else:
                p=out/(key+'.json')
                if digest(p)!=files[p.name]:
                    raise ValueError("changed text")
                item=json.loads(p.read_bytes())
                if (item['id'],item['arm'])!=(job['id'],arm):
                    raise ValueError("mismatched assignment")
                text=item['text']
            records.append((key,job['prompt'],text))
    return records


def shuffle(records,reviewer):
    rows=list(records)
    random.Random(631911+reviewer).shuffle(rows)
    return list(enumerate(rows,1))


def exported(records,reviewer,target):
    folder=target/str(reviewer)
    folder.mkdir(exist_ok=False,parents=True)
    (folder/'RULES.md').write_bytes((SOURCE/'BLIND.md').read_bytes())
    for i,(_,prompt,text) in shuffle(records,reviewer):
        with (folder/f'q{(i-1)//6+1:02d}.md').open('a') as f:
            print(f'### {i:02d}\n{prompt}\n\n{text}\n',file=f)


def import_ratings(records,reviewer,target):
    path=target/str(reviewer)/'ratings.txt'
    marks={}
    for line in path.read_text().splitlines():
        if line.strip():
            part=line.split(maxsplit=2)
            if (len(part)<2 or len(part[1])!=5 or set(part[1])-{'0','1'}
                or ('0' in part[1] and len(part)!=3) or int(part[0]) in marks):
                raise ValueError("invalid format")
            marks[int(part[0])]=dict(marks=part[1],reason=part[2] if len(part)>2 else '')
    if set(marks)!=set(range(1,13)):
        raise ValueError("incomplete")
    return dict(sha256=digest(path),rows={key:marks[i] for i,(key,_,_) in shuffle(records,reviewer)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('ref',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--join',action='store_true')
    args=cli.parse_args()
    records=items(args.out,args.ref)
    if args.join:
        ratings={i:import_ratings(records,i,args.folder) for i in [1,2]}
        (HERE/'ratings.json').write_text(json.dumps(ratings,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
        for arm in 'ABC':
            group=[(ratings[1]['rows'][key]['marks'],ratings[2]['rows'][key]['marks'])
                   for key,_,_ in records if key.startswith(arm)]
            print(arm,group)
    else:
        for i in [1,2]:
            exported(records,i,args.folder)
