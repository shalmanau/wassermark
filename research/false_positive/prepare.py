"""Reconstruct the four aligned HC3 negative sets and publish hashes only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from research.lexical.coverage import hc3
from wassermark.wordcode import words


URL='https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/4d0ff18143b5a7e1b1e79beb540c04549d1e59d3/all.jsonl'
SHA='ee231f82283d754050a4dc58ecf9331afaf5daea7283c6da0b096ed0fb2774cf'
NAMES=('en-human','en-chat','ru-human','ru-chat')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def prepare(corpus,out,report):
    import pyarrow.parquet as pq
    import requests
    corpus.mkdir(exist_ok=True,parents=True)
    file=corpus/'HC3-en.jsonl'
    if not file.exists():
        r=requests.get(URL,timeout=180)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest()!=SHA:
            raise ValueError('HC3 source mismatch')
        file.write_bytes(r.content)
    assert digest(file)==SHA
    exclusion,ids=hc3(corpus)
    def clean(t):
        return ' '.join(words(t or '')[:160])
    seen={clean(t) for items in exclusion.values() for t in items}
    blocked=set(ids)
    en=[json.loads(r) for r in file.read_text().splitlines()]
    ru=pq.read_table(corpus/'HC3-ru.parquet',columns=['id','human_answers','chatgpt_answers'],use_threads=False)
    assert len(en)==len(ru)==24322
    n=0
    chosen=[]
    with out.open('x') as stream:
        for i in np.random.default_rng(6601).permutation(len(ru)):
            i=int(i)
            if i in blocked:
                continue
            assert int(ru.column('id')[i].as_py())==i
            texts=[clean(items[0] if items else '') for items in [en[i]['human_answers'],en[i]['chatgpt_answers'],
                     ru.column('human_answers')[i].as_py(),ru.column('chatgpt_answers')[i].as_py()]]
            if min(len(t.split()) for t in texts)<30 or len(set(texts))!=4 or seen.intersection(texts):
                continue
            seen.update(texts)
            chosen.append(i)
            stream.write(json.dumps(dict(id=i,**dict(zip(NAMES,texts,strict=True))),ensure_ascii=False)+'\n')
            n+=1
            if n==6000:
                break
    meta=dict(n=n, groups=NAMES, ids_sha256=hashlib.sha256(np.asarray(chosen,dtype='<u4').tobytes()).hexdigest(),
              en_sha256=SHA,ru_sha256=digest(corpus/'HC3-ru.parquet'),data_sha256=digest(out))
    report.write_text(json.dumps(meta,indent=2)+'\n')
    print(n,meta['data_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['corpus','out','report']:
        p.add_argument(name,type=Path)
    prepare(**vars(p.parse_args()))
