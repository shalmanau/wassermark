"""Public sample chosen without checking whether writing will work."""
import hashlib
import json
from pathlib import Path
import sys
import re
import pyarrow.parquet as pq

from research.meaning_length.select import SECOND
from research.meaning_studio.paragraphs import BAD
from wassermark.meaning_text import words

FOLDER=Path(__file__).parent
TARGETS=(120,200,320,520)


def choose(text,target):
    group=[]
    size=0
    for p in text.splitlines():
        p=p.strip()
        if not p:continue
        n=len(words(p))
        if n<12 or BAD.search(p) or p[-1] not in '.!?»':
            group=[]
            size=0
            continue
        group.append((p,n))
        size+=n
        while size>target*1.6:
            size-=group.pop(0)[1]
        if size>=target:
            return '\n\n'.join(x for x,_ in group)


def sample(source,count=240):
    with source.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==SECOND
    banned={r['id'] for r in json.loads((FOLDER.parent/'meaning_length/index.json').read_text())}
    start=25000
    n=0
    hashes=set()
    for b,batch in enumerate(pq.ParquetFile(source).iter_batches(1024)):
        if (b+1)*1024<=start:continue
        for line,r in enumerate(batch.to_pylist(),1024*b):
            if line<start or 'wiki-'+r['id'] in banned:continue
            target=TARGETS[n%4]
            s=choose(r['text'],target)
            if not s:continue
            key=hashlib.sha256(s.encode()).hexdigest()
            if key in hashes:continue
            hashes.add(key)
            yield dict(id='wiki-'+r['id'],index=line,target=target,words=len(words(s)),text=s,
                       sha256=key,url=r['url'],title=r['title'],split='train' if n<160 else 'check')
            n+=1
            if n==count:return
            start=line+25
    raise ValueError(f'not enough texts, found {n}')


def main(source,output):
    rows=list(sample(source))
    print(len(rows),sum(r['words'] for r in rows),rows[-1]['index'])
    output.write_text(json.dumps(rows,ensure_ascii=False)+'\n')
    for r in rows:del r['text']
    (FOLDER/'index.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
