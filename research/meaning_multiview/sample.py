"""Use complete articles rather than concatenating unrelated passages."""
from pathlib import Path
from hashlib import sha256,file_digest
from collections import Counter
import json
import sys
import pyarrow.parquet as pq

from research.meaning_length.select import SECOND
from research.meaning_studio.paragraphs import BAD
from wassermark.meaning_text import words


def sample(source):
    with source.open('rb') as f:assert file_digest(f,'sha256').hexdigest()==SECOND
    banned={r['id'] for r in json.loads((Path(__file__).parent.parent/'meaning_length/index.json').read_text())}
    stats=Counter()
    for b,batch in enumerate(pq.ParquetFile(source).iter_batches(1024)):
        if (b+1)*1024<=35000:continue
        for line,r in enumerate(batch.to_pylist(),1024*b):
            s=r['text'].strip()
            if line<35000 or 'wiki-'+r['id'] in banned or not 7500<=len(s)<=140000:continue
            n=len(words(s))
            if n<4500:continue
            count=sum(nw for p in s.splitlines() if (nw:=len(words(p)))>=12 and
                      p.rstrip()[-1] in '.?!»' and not BAD.search(p.strip()))
            if count<.65*n:continue
            group='medium' if n<=7500 else 'long' if n<=11000 else 'large'
            stats[group]+=1
            if stats[group]>4:continue
            yield dict(id='wiki-'+r['id'],index=line,group=group,words=n,characters=len(s),text=s,
                       sha256=sha256(s.encode()).hexdigest(),url=r['url'],title=r['title'])
    print(dict(stats))


def main(source,output):
    rows=list(sample(source))
    output.write_text(json.dumps(rows,ensure_ascii=False)+'\n')
    for r in rows:
        print(r['id'],r['words'],r['characters'],r['title'][:45])
        del r['text']
    (Path(__file__).parent/'index.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
