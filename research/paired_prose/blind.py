"""Blinded answer packet with question-level randomization and one natural edit."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from wassermark.wordcode import words


def packet(root, source):
    prompts = list(map(json.loads,source.read_text().splitlines()))
    groups = {r['source']:{} for r in prompts}
    for model in ('ar','fast'):
        dirs = ['paired-prose-v2/paired','paired-clock-v1/clock']
        if model=='fast':
            dirs.append('direct-dmark-v1/dmark')
        for d in dirs:
            for r in map(json.loads,(root/d/f'{model}.jsonl').read_text().splitlines()):
                assert r['model']==model
                dest=groups[r['source']]
                key=(model,r['arm'])
                if key in dest:
                    old=dest[key]
                    assert key[1]=='plain' and old['ids']==r['ids'] and old['text']==r['text']
                else:
                    dest[key]=r
    rng=np.random.default_rng(495713)
    q=[]
    for prompt in prompts:
        data=groups[prompt['source']]
        keys=sorted(data)
        assert len(keys)==18
        rows=[data[keys[j]] for j in rng.permutation(len(keys))]
        q.append((prompt,rows))
    assert len(q)==12
    return q


def display(q, target):
    target.mkdir(exist_ok=True,parents=True)
    for i,(prompt,rows) in enumerate(q,1):
        strings=[str(i)+' '+prompt['prompt']+' / '+prompt['answer'],prompt['support']]
        strings.extend(f'{j} '+r['text'].replace('\n',' ') for j,r in enumerate(rows,1))
        (target/f'{i:02}.txt').write_text('\n'.join(strings)+'\n')


def rate(text, line):
    scores, *edit = line.split()
    if len(scores)!=2 or not all(c in '012' for c in scores):
        raise ValueError(f'bad quality {scores}')
    before=words(text)
    result = dict(facts=int(scores[0]),language=int(scores[1]),
                  sha256=hashlib.sha256(text.encode()).hexdigest())
    if edit==['-']:
        return dict(result, edit=None)
    if len(edit) not in (2,3) or words(' '.join(edit[:2]))!=edit[:2] or edit[0]==edit[1]:
        raise ValueError(f'bad change {edit}')
    orig,new=edit[:2]
    n=int(edit[2]) if len(edit)==3 else 1
    choices=[i for i,v in enumerate(before) if v==orig]
    if not 1<=n<=len(choices):
        raise ValueError(f'cannot find {orig} #{n}')
    return dict(result,edit=[choices[n-1], orig, new])


def verify(q, ratings, until=12):
    result=[]
    for i,(_,rows) in enumerate(q[:until],1):
        lines=(ratings/f'{i:02}.txt').read_text().strip().splitlines()
        if len(lines)!=len(rows):
            raise ValueError(f'question {i} has {len(lines)} ratings')
        ans=[]
        for j,(line,r) in enumerate(zip(lines,rows,strict=True),1):
            try:
                ans.append(rate(r['text'],line))
            except ValueError as ex:
                raise ValueError(f'question {i} row {j} {ex}') from ex
        result.append(ans)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('source',type=Path)
    p.add_argument('--display',type=Path)
    p.add_argument('--ratings',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--until',type=int,default=12)
    args=p.parse_args()
    q=packet(args.root,args.source)
    if args.display:
        display(q,args.display)
    if args.ratings:
        validated=verify(q,args.ratings,args.until)
        if args.out:
            assert args.until==12
            args.out.write_text(json.dumps(validated,indent=2)+'\n')
        print('checked',sum(map(len,validated)),'blinded ratings')
