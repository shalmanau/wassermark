"""Deterministic contiguous excerpts for the Russian 1,000-word task."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import WORD_RE


def excerpt(text, exact=False):
    # Keep paragraph boundaries. Do not select or replace individual sentences
    # according to any properties of the editing algorithm.
    text = re.sub(r'[ \u00a0\u202f\t]+', ' ', text.strip())
    if not 5900 <= len(text) <= 120000:
        return
    spans = list(sentences(text[:19000]))
    count = [0]
    for _, s in spans:
        count.append(count[-1]+len(WORD_RE.findall(s)))
    if count[-1] < 980:
        return
    for i, (start, first) in enumerate(spans):
        if count[i] > (1000 if exact else 60):
            break
        if not first[0].isupper() or not first.endswith(('.', '!', '?')):
            continue
        choices = []
        for j in range(i+1, len(spans)+1):
            n = count[j]-count[i]
            if n>1020:
                break
            if (n != 1000 if exact else n<980):
                continue
            at, sent = spans[j-1]
            if not sent.endswith(('.', '!', '?')):
                continue
            frag = text[start:at+len(sent)]
            if (not 25<=j-i<=105 or len(re.findall('[а-яёА-ЯЁ]',frag)) < .68*len(frag) or
                    sum(len(s) for s in frag.splitlines() if not s.endswith(('.', '!', '?')))>.07*len(frag)
                    or frag.count('«')!=frag.count('»') or frag.count('(')!=frag.count(')')):
                continue
            choices.append((abs(n-1000),frag))
        if choices:
            return min(choices)[1]


def main():
    import pyarrow.parquet as pq
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,default=154)
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--last',type=int,default=2**31)
    p.add_argument('--size',type=int,default=16)
    p.add_argument('--exact',action='store_true')
    args=p.parse_args()
    candidates=[]
    file=pq.ParquetFile(args.input)
    offset=0
    for chunk in file.iter_batches(batch_size=1024):
        if offset>=args.last:break
        if offset+chunk.num_rows>args.first:
            for i,doc in enumerate(chunk.to_pylist(),offset):
                if not args.first<=i<args.last:continue
                frag=excerpt(doc['text'],args.exact)
                if frag:
                    candidates.append(dict(id=doc['id'],title=doc['title'],url=doc['url'],row=i,
                                           words=len(WORD_RE.findall(frag)),text=frag))
        offset+=chunk.num_rows
    print(len(candidates),'eligible')
    random.Random(args.seed).shuffle(candidates)
    if len(candidates)<args.size:
        raise ValueError('Not enough examples')
    with args.output.open('w') as f:
        for record in candidates[:args.size]:
            print(json.dumps(record,ensure_ascii=False),file=f)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())
if __name__=='__main__':main()
