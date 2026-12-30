"""Measure the public reader on two fixed corpora, never logging text."""
from __future__ import annotations

from collections import Counter
import json
from hashlib import sha256, file_digest
from pathlib import Path
import sys
import time

from research.meaning_studio.negatives import KEYS, documents, wilson
from research.meaning_length.select import SECOND
from wassermark.meaning_protocol import read, Conflict
from wassermark.meaning_text import words, _pieces


def russian(source):
    import pyarrow.parquet as pq
    with source.open('rb') as f:
        assert file_digest(f,'sha256').hexdigest()==SECOND
    excluded=Path(__file__).parent.parent/'meaning_length/index.json'
    banned={r['id'] for r in json.loads(excluded.read_bytes())}
    urls,hashes=set(),set()
    for k,batch in enumerate(pq.ParquetFile(source).iter_batches(1024)):
        for i,r in enumerate(batch.to_pylist(),1024*k):
            if 'wiki-'+r['id'] in banned or r['url'] in urls:
                continue
            s=r['text'].strip()
            if len(s)>30000:continue
            w=words(s)
            if len(w)<80: continue
            digest=sha256(' '.join(w).encode()).digest()
            if digest in hashes: continue
            urls.add(r['url'])
            hashes.add(digest)
            yield i,'ru',s,len(w)
            if len(hashes)>=15000:return
    raise RuntimeError('fewer than 15000 eligible texts')


def measure(source,output):
    data=list(russian(source) if source.suffix=='.parquet' else documents(source))
    print(source.name,len(data),flush=True)
    samples=[(i,lang,s,n,_pieces(s).n) for i,lang,s,n in data]
    result=[]
    for key in KEYS:
        t=time.monotonic()
        stats={}
        positives=[]
        for i,lang,s,n,g in samples:
            r=read(s,key=key)
            kind='conflict' if isinstance(r,Conflict) else (r.method if r else None)
            for tag in ('all',lang if lang in ('ru','en') else 'other','64+' if g>=64 else '1-63'):
                d=stats.setdefault(tag,Counter())
                d['n']+=1
                d['words']+=n
                if kind: d[kind]+=1
                if kind and kind!='conflict':
                    d['any']+=1
                    d['strong']+=int(not r.tentative)
            if kind:positives.append([i,lang,g,kind])
        secs=round(time.monotonic()-t,3)
        for group,c in stats.items():
            for kind in ('strong','any'):
                c[kind]+=0
                c[kind+'_wilson']=wilson(c[kind]/c['n'],c['n'])
        print(key,secs,dict(stats['all']),flush=True)
        result.append(dict(key=key.decode(),stats=stats,positives=positives,seconds=secs))
        output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':measure(*map(Path,sys.argv[1:]))
