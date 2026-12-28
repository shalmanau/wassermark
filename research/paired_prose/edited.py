"""Produce canonical inputs for the DMark follow-up after locking B5q scores."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from research.paired_prose.blind import packet
from research.paired_prose.run import reader, KEY
from wassermark.wordcode import words
from wassermark.prose_token import ProseToken


def data(root, source):
    labels=json.loads(Path(__file__).with_name('ratings.json').read_bytes())
    q=packet(root,source)
    for i,((prompt,rows),scores) in enumerate(zip(q,labels,strict=True)):
        for j,(r,s) in enumerate(zip(rows,scores,strict=True)):
            assert hashlib.sha256(r['text'].encode()).hexdigest()==s['sha256']
            v=words(r['text'])
            pos,before,after=s['edit']
            assert v[pos]==before and after!=before and words(after)==[after]
            v[pos]=after
            yield i*18+j,r,s,' '.join(v)


def prepare(root,source,models,out):
    ddir=root/'direct-dmark-v1'/'dmark'
    scores={(r['source'],r['arm']):r['scores']['clean'] for r in map(json.loads,(ddir/'fast.jsonl').read_text().splitlines())}
    tok=ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    norm=reader(tok,'absolute',KEY)
    d=[]
    for i,r,s,t in data(root,source):
        if r['model']=='fast' and r['arm'] in ('plain','native','logit'):
            ids=norm.ids(r['text'])
            d.append(dict(id=i,original=ids,edited=norm.ids(t),z=scores[r['source'],r['arm']]['z']))
    assert len(d)==36
    out.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(len(d),hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','source','models','out'):
        p.add_argument(name,type=Path)
    prepare(**vars(p.parse_args()))
