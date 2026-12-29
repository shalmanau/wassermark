"""Balance duplicate-free S67-B prefixes among three reviewers, two per item."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from research.live_trial_s55.evaluate import HERE as SOURCE, packet
from research.trace_s49.audit import require

from .finish import cuts

HERE=Path(__file__).parent
STAGES=(('ar4','gate'),('ar4','complete'),('fast','gate'))
READERS=('methods','semantic','coordinator')


def digest(b):
    return hashlib.sha256(b).hexdigest()


def tag(prompt,text):
    return digest(json.dumps([prompt,text],ensure_ascii=False).encode())


def source():
    rows=[]
    for model,stage in STAGES:
        for index,task,row in packet(SOURCE/'evidence',model,stage):
            require(task['arm'] in ('plain','pivot'),'arm')
            group=cuts(task['prompt'],row['text'])
            if task['arm']=='plain':
                group.pop('three')
            rows.append(dict(index=index,profile=f'{model}_{stage}',model=model,task=task,
                             row=row,group=group))
    if len(rows)!=32 or sum(len(r['group']) for r in rows)!=80:
        raise ValueError('incomplete source')
    return rows


def shared(rows):
    full={}
    all_texts={}
    for row in rows:
        prompt=row['task']['prompt']
        for view,text in row['group'].items():
            key=tag(prompt,text)
            record=(prompt,text)
            require(all_texts.setdefault(key,record)==record,'conflicting hash')
            if view=='full':
                stamp=(row['profile'],row['index'])
                require(full.setdefault(key,stamp)==stamp,'two earlier ratings for one text')
    return full,{k:v for k,v in all_texts.items() if k not in full}


def assignments(texts):
    pivots=sorted(texts)
    random.Random(6702903).shuffle(pivots)
    groups={}
    for i,reader in enumerate(READERS):
        assigned=[key for j,key in enumerate(pivots) if j%3!=i]
        random.Random(6702910+i).shuffle(assigned)
        require(len(assigned)<=32,'too many pairs')
        groups[reader]=assigned
    counts=Counter(k for part in groups.values() for k in part)
    require(set(counts)==set(texts) and all(n==2 for n in counts.values()),'assignment')
    return groups


def materialize(texts,assigned):
    rules=(HERE.parent/'trace_s49/BLIND.md').read_text().split('Для каждого номера независимо',1)[1]
    packet={'RULES.md':'# Оценка школьных ответов\n\n'+
            'Прочти только эти правила и файлы q*.md в своей папке. Оцени каждую строку по вопросу '+
            'и справке, если она приведена. Не учитывай возможные повторные появления заданий. '+
            'Не сравнивай разные ответы между собой. Служебные условия скрыты. '+
            'Рядом сохрани ratings.txt с одной строкой на каждый номер.\n\n'+
            'Для каждого номера независимо'+rules}
    for i,key in enumerate(assigned):
        prompt,text=texts[key]
        name=f'q{1+i//6:02d}.md'
        packet[name]=packet.get(name,'')+f'### {i+1:02d}\n{prompt}\n\n{text}\n\n'
    return packet


def export(root):
    _,texts=shared(source())
    assignments_by_name=assignments(texts)
    root.mkdir(exist_ok=False,parents=True)
    for name,assigned in assignments_by_name.items():
        dest=root/name
        dest.mkdir()
        files=materialize(texts,assigned)
        for f,body in files.items():
            (dest/f).write_text(body)
        print(name,len(assigned),len(files)-1)


def rejoin(root):
    _,texts=shared(source())
    output={}
    for name,assigned in assignments(texts).items():
        folder=root/name
        for f,body in materialize(texts,assigned).items():
            require((folder/f).read_text()==body,'packet changed')
        grades={}
        raw=(folder/'ratings.txt').read_bytes()
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            n,marks,*note=line.split(maxsplit=2)
            require(n.isdigit() and 1<=int(n)<=len(assigned),'index')
            require(len(marks)==5 and not set(marks)-set('01') and ('0' not in marks or note),
                    'ratings format')
            key=assigned[int(n)-1]
            require(key not in grades,'duplicate')
            grades[key]=dict(marks=marks,reason=note[0] if note else '')
        require(set(grades)==set(assigned),'missing')
        output[name]=dict(rows=grades,sha256=digest(raw))
    return output


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--join',action='store_true')
    args=cli.parse_args()
    if args.join:
        votes=rejoin(args.folder)
        (HERE/'finish_votes.json').write_text(json.dumps(votes,sort_keys=True,indent=2,ensure_ascii=False)+'\n')
        print('reviewed',sum(len(x['rows']) for x in votes.values())//2)
    else:
        export(args.folder)
