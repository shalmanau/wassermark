"""One fixed masked packet covering both R2L and R2S."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

from research.length.generate import META


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def packet(root,data):
    assert hashlib.sha256(data.read_bytes()).hexdigest() == META['files']['pilot']['sha256']
    prompts = rows(data)
    groups = {r['source']: {} for r in prompts}
    for model in ('ar','fast'):
        for name in ('length-1-v1/length','r2s-prose-v1/r2s'):
            for r in rows(root/name/(model+'.jsonl')):
                assert r['model']==model
                dest=groups[r['source']]
                key=(model,r.get('instruction','long'),r['arm'])
                if key in dest:
                    old=dest[key]
                    assert key[2]=='plain'
                    if old['ids']==r['ids'] and old['text']==r['text']:
                        continue
                    key=(model,'long','plain2')
                dest[key]=r
    rng = np.random.default_rng(443711)
    for prompt in prompts:
        data=groups[prompt['source']]
        keys=sorted(data)
        assert 28<=len(keys)<=30
        yield prompt, [(keys[i],data[keys[i]]) for i in rng.permutation(len(keys))]


def view(root,data,folder):
    folder.mkdir(exist_ok=True,parents=True)
    for i,(prompt,g) in enumerate(packet(root,data),1):
        strings=[str(i)+' '+prompt['prompt']+' / '+prompt['answer'],prompt['support']]
        strings.extend(f'{j} '+r['text'].replace('\n',' ') for j,(_,r) in enumerate(g,1))
        (folder/f'{i:02}.txt').write_text('\n'.join(strings)+'\n')
        print(i, len(g), sum(len(x) for x in strings))


def report(root,data,grades,out):
    groups=defaultdict(list)
    ratings=grades.read_text().strip().splitlines()
    for (prompt, g), line in zip(packet(root,data),ratings,strict=True):
        for (k,r), z in zip(g,line.split(),strict=True):
            assert len(z)==3 and set(z)<=set('012')
            groups['-'.join(k)].append(z)
    stats={}
    for tag,scores in sorted(groups.items()):
        strict=[int(z[:2]=='22') for z in scores]
        full=[int(z=='222') for z in scores]
        stats[tag]=dict(n=len(scores),strict=sum(strict),detailed=sum(full),scores=scores,
                        means=np.mean([[int(x) for x in z] for z in scores],axis=0).tolist())
    for tag,z in stats.items():
        model,kind,arm=tag.split('-')
        if kind=='long':
            p=stats[f'{model}-long-plain']['strict']
            z['gate']=z['strict']>=max(4,p-1) and z['detailed']>=3
        print(tag,z['strict'],z['detailed'],z.get('gate','-'))
    out.write_text(json.dumps(dict(sha256=hashlib.sha256(grades.read_bytes()).hexdigest(),
                                   results=stats),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--grades',type=Path)
    a=p.parse_args()
    if a.grades:
        report(a.root,a.data,a.grades,a.out)
    else:
        view(a.root,a.data,a.out)
