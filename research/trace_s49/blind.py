"""S49. Supply only prompts and generated strings to two separate readers."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).parent
FILES = {'ar4': ('answers',), 'paired': ('ar','fast')}
ORDERS = {**FILES, 'cpu': ('answers',), 'fastcpu': ('fast',)}
SIZES = {'ar4':48,'paired':24,'cpu':12,'fastcpu':12}


def read(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def packet(root: Path, stage, ix):
    jobs = {j['id']: j for j in read(HERE / 'questions.jsonl')}
    rows = [r for f in ORDERS[stage] for r in read(root / (f+'.jsonl'))]
    rows.sort(key=lambda r:(r['model'],r['id']))
    if len({(r['model'],r['id']) for r in rows}) != SIZES[stage]:
        raise ValueError('incomplete packet')
    random.Random(490357+ix*300+len(rows)).shuffle(rows)
    for i, row in enumerate(rows,1):
        number = f'{i:02d}'
        prompt = jobs[row['id']]['prompt']
        text = f"### {number}\n{prompt}\n\n{row['text']}\n\n"
        yield number, text, row['model'] + '-' + row['id']


def export(root, stage, ix, out):
    out.mkdir(exist_ok=False, parents=True)
    (out/'RULES.md').write_bytes((HERE/'BLIND.md').read_bytes())
    for number, text, _ in packet(root,stage,ix):
        with (out / ('q%02d.md'%((int(number)-1)//6+1))).open('a') as f:
            f.write(text)
    print(f'{out} ready')


def results(root, stage, path, ix):
    ratings = {}
    for line in path.read_text().splitlines():
        if line.strip():
            fields = line.strip().split(maxsplit=2)
            num, marks = fields[:2]
            if (len(marks)!=5 or set(marks)-set('01') or
                    ('0' in marks and len(fields)<3) or num in ratings):
                raise ValueError('invalid rating '+num)
            ratings[num] = dict(marks=marks, reason=fields[2] if len(fields)>2 else '')
    out = {}
    for num, _, row in packet(root,stage,ix):
        out[row] = ratings.pop(num)
    if ratings:
        raise ValueError('unexpected rating')
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=ORDERS)
    cli.add_argument('root', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--join', action='store_true')
    args = cli.parse_args()
    if args.join:
        data = {}
        for i in [1,2]:
            source = args.out / str(i) / 'ratings.txt'
            data[str(i)] = dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                rows=results(args.root, args.stage, source, i))
        (HERE / ('quality_'+args.stage+'.json')).write_text(
            json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
    else:
        for i in [1,2]:
            export(args.root,args.stage,i,args.out/str(i))
