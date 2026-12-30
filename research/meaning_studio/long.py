"""Public longer prose, chosen by document index and length only."""
from pathlib import Path
import hashlib
import json
import sys
import re
import time
import pyarrow.parquet as pq

from .paragraphs import BAD,DIGEST
from wassermark.meaning_editor import grammar,accept,sentences,language
from wassermark.meaning_text import words,estimate,encode,decode

SIZES=(800,1400,2450,3500)
PAYLOADS=('h','hu','да','Река','6wYqT2Zp')


def corpus(path):
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==DIGEST
    offset=0
    count=[0]*4
    for block in pq.ParquetFile(path).iter_batches(1024):
        for line,r in enumerate(block.to_pylist(),offset):
            k=line//10000
            if k>=4:break
            if count[k]>=2:continue
            n=0
            paragraphs=[]
            for p in (a.strip() for a in r['text'].splitlines() if a.strip()):
                if BAD.search(p) and len(p.split())>3:break
                paragraphs.append(p)
                n+=len(words(p))
                if n<SIZES[k]:continue
                if n>1.3*SIZES[k] or len(paragraphs)<5 or p[-1] not in '.!?»':break
                text='\n\n'.join(paragraphs)
                if len(text)>30000:break
                yield dict(id='wiki-'+r['id'],title=r['title'],url=r['url'],text=text,
                           words=n,paragraphs=len(paragraphs),index=line,minimum=SIZES[k],
                           sha256=hashlib.sha256(text.encode()).hexdigest())
                count[k]+=1
                break
        offset+=len(block)
        if sum(count)==8:break
    print('coverage',count,flush=True)


def trial(s,edits):
    records=[]
    for msg in PAYLOADS:
        t=time.monotonic()
        q=encode(s,msg,edits)
        elapsed=time.monotonic()-t
        if q:assert decode(q.text).message==msg
        records.append(dict(message=msg,seconds=round(elapsed,4),wrote=bool(q),
                    protected=q.protected if q else None,changes=len(q.edits) if q else 0))
    return records


def run(parser,source,folder):
    rows=list(corpus(source))
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'long.json').write_text(json.dumps(rows,ensure_ascii=False)+'\n')
    results=[]
    for r in rows:
        t=time.monotonic()
        s=r['text']
        edits=[accept(p) for a,b in sentences(s) for p in grammar(b,a,parser,language(b))]
        secs=time.monotonic()-t
        stats=trial(s,edits)
        idx={k:v for k,v in r.items() if k!='text'}
        results.append(dict(**idx,choices=len(edits),years=sum('year' in e.kind for e in edits),
                            bits=round(estimate(s,edits),2),seconds=round(secs,3),results=stats))
        print(r['id'],r['title'][:45],r['words'],len(edits),results[-1]['bits'],round(secs,1),
              ''.join('A' if v['protected'] else 'B' if v['wrote'] else '-' for v in stats),flush=True)
        (folder/'grammar_long.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
