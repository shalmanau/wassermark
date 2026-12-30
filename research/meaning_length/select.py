"""Public long prose. The gate uses length and dates only, with ordinary controls."""
import hashlib
from pathlib import Path
import json
import re
import sys
import pyarrow.parquet as pq

from research.meaning_studio.paragraphs import BAD,DIGEST
from wassermark.meaning_text import words

CALENDAR=re.compile(r'\b[12]\d{3}\s+год(?:а|у|ом|е)?\b',re.I)


def block(lines):
    best=0
    lengths=[len(x)+2 for x in lines]
    lo=0
    total=0
    win=None
    for hi,item in enumerate(lines):
        if BAD.search(item) or (len(item.split())<6 and item[-1] not in '.!?»'):
            lo=hi+1
            total=0
            continue
        total+=lengths[hi]
        while total>29_502:
            total-=lengths[lo]
            lo+=1
        if total>best and hi+1-lo>=8 and item[-1] in '.!?»':
            win=(lo,hi+1)
            best=total
    if not win:return
    left,right=win
    s='\n\n'.join(lines[left:right])
    n=len(words(s))
    if n<1900:return
    return dict(text=s,first=left,paragraphs=right-left,words=n,characters=len(s),
                dates=len(CALENDAR.findall(s)),sha256=hashlib.sha256(s.encode()).hexdigest())


SECOND='30a2bd638e0556d1d09d459fd5ef5a4a7accbd54a7cc452798770bd80481dc5f'


def eligible(source,shard):
    expected=DIGEST if shard==10 else SECOND
    with source.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    sample=[]
    for k,b in enumerate(pq.ParquetFile(source).iter_batches(1000)):
        if shard==10 and k<44:continue
        if shard==10 and k>=49:break
        for line,r in enumerate(b.to_pylist(),k*1000):
            item=block([s.strip() for s in r['text'].splitlines() if s.strip()])
            if item:
                sample.append(dict(**item,id='wiki-'+r['id'],index=line,shard=shard,title=r['title'],url=r['url']))
    print(shard,len(sample),'eligible',flush=True)
    return sample


def select(source,next_file):
    sample=eligible(source,10)+eligible(next_file,11)
    controls=[dict(group='ordinary',**x) for x in sample[:6]]
    rich=[dict(group='chronology',**x) for x in sorted(sample[6:],key=lambda x:-x['dates'])[:6]]
    return controls+rich


def main(src,next_file,out,index):
    rows=select(src,next_file)
    out.write_text(json.dumps(rows,ensure_ascii=False)+'\n')
    for r in rows:
        print(r['id'],r['words'],r['dates'],r['title'][:45])
        del r['text']
    index.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
