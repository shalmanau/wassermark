"""Fixed contiguous prose excerpts from a publicly attributed encyclopedia."""
from __future__ import annotations
from hashlib import sha256,file_digest
import argparse
from pathlib import Path
import json
import re
import pyarrow.parquet as pq

from wassermark.meaning_text import words

DIGEST='f480c34cd725c63ce276a322ac2f06aa97c3b356c4574a94fb5a273a1501857b'
SPLITS={'dev':(42000,60000,6,4,185,360),'test':(60000,75000,12,4,185,360),
        'long':(75000,92500,6,9,530,1150)}
BAD=re.compile(r'^[*#|:;–—-]|(?:https?://|www\.|\[\[|\]\]|\{\{|\}\}|\(\s*\)|\t)')


def sample(path,split):
    with path.open('rb') as f:
        if file_digest(f,'sha256').hexdigest()!=DIGEST:raise ValueError('wrong snapshot')
    start,end,n,k,lo,hi=SPLITS[split]
    rows=pq.ParquetFile(path)
    offset=0
    count=0
    stride=1 if split=="dev" else (end-start)//n
    for block in rows.iter_batches(2048):
        if offset+len(block)<=start:
            offset+=len(block)
            continue
        for line,r in enumerate(block.to_pylist(),offset):
            if line<start+stride*count:continue
            if line>=end:raise ValueError('not enough contiguous prose')
            lines=[p.strip() for p in r['text'].splitlines() if p.strip()]
            for i in range(len(lines)-k+1):
                group=lines[i:i+k]
                if any(BAD.search(v) or v[-1] not in '.!?»' or len(v.split())<22 for v in group):continue
                s='\n\n'.join(group)
                w=len(words(s))
                if not lo<=w<=hi:continue
                yield dict(id='wiki-'+str(r['id']),text=s,title=r['title'],url=r['url'],
                    index=line,first=i,paragraphs=k,words=w,sha256=sha256(s.encode()).hexdigest())
                count+=1
                break
            if count==n:return
        offset+=len(block)
    raise ValueError('short file')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('split',choices=SPLITS)
    p.add_argument('output',type=Path)
    p.add_argument('--index',type=Path)
    a=p.parse_args()
    result=list(sample(a.source,a.split))
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for r in result:
        del r['text']
        print(r['id'],r['words'],r['title'])
    if a.index:a.index.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
