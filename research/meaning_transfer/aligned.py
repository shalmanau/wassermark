"""Construct alternative-in-context training pairs from aligned NMT diffs."""
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import chain
import json
from pathlib import Path
import random
import re
import hashlib

TOKEN = re.compile(r"\w+(?:-\w+)*|[^\s]")


def vocabulary(spans):
    rows=json.loads(spans.read_bytes())
    table=defaultdict(list)
    for u,v,a,b,h,s in rows:
        if h<1 or s<.54 or min(len(u),len(v))<3:continue
        if max(len(u.split()),len(v.split()))>3:continue
        if u.startswith('не')!=v.startswith('не'):continue
        table[u].append(v)
        table[v].append(u)
    return table


def windows(x,y,table):
    a,b=([w.group().lower().replace('ё','е') for w in TOKEN.finditer(s)] for s in (x,y))
    if not (6<=len(a)<=46 and 6<=len(b)<=46):return
    match=SequenceMatcher(None,a,b,autojunk=False)
    for tag,i,j,k,l in match.get_opcodes():
        if tag!='replace' or j-i>3 or l-k>3:continue
        u,v=' '.join(a[i:j]),' '.join(b[k:l])
        if u not in table or v not in table[u]:continue
        if i*k and a[i-1]!=b[k-1]:continue
        if j<len(a) and l<len(b) and a[j]!=b[l]:continue
        yield (' '.join(a[max(i-10,0):i]),u,' '.join(a[j:j+10]),v)
        yield (' '.join(b[max(k-10,0):k]),v,' '.join(b[l:l+10]),u)


def corpus(file,span,target,seed):
    import pyarrow.parquet as pq
    table=vocabulary(span)
    rng=random.Random(seed)
    all_rows=[]
    found=defaultdict(list)
    bucket=defaultdict(list)
    seen=set()
    for block in pq.ParquetFile(file).iter_batches(18000,columns=['original','ru','forward_entailment','backward_entailment','p_good']):
        for x,y,p,q,r in zip(*[c.to_pylist() for c in block.columns]):
            if r<.55 or min(p,q)<.55:continue
            for record in windows(x,y,table):
                left,w,right,v=record
                label=left+' '+w+' '+right
                if label in seen:continue
                seen.add(label)
                split=int(int.from_bytes(hashlib.blake2s(x.encode(),digest_size=2).digest(),'little')%32==0)
                bucket[split].append(record)
                found[split,w].append(record)
        if len(bucket[0])>=target*2 and len(bucket[1])>=4048:break
    for split,n in ((0,target),(1,2048)):
        bank=bucket[split]
        rng.shuffle(bank)
        rows=[]
        for left,w,right,v in bank:
            true=(left,w,right,v)
            others=found[split,w]
            edges=[o for o in table[w][:16] if o!=v]
            neg=None
            if len(others)>1 and (rng.random()<.30 or not edges):
                for _ in range(5):
                    a,_,b,y=rng.choice(others)
                    if y!=v and (a,b)!=(left,right):
                        neg=(a,w,b,v)
                        break
            if neg is None and edges:
                neg=(left,w,right,rng.choice(edges))
            if neg is None:continue
            rows.append((true,neg))
            if len(rows)>=n:break
        print('comparisons',split,len(rows),'of',len(bank),flush=True)
        if len(rows)<n//2:raise ValueError('insufficient data')
        all_rows.append(rows[:(len(rows)//64)*64])
    return all_rows


def context(s,begin,end,alt):
    def tokens(text):
        return [w.lower().replace("ё","е") for w in TOKEN.findall(text)]
    return (' '.join(tokens(s[:begin])[-10:]),' '.join(tokens(s[begin:end])),
            ' '.join(tokens(s[end:])[:10]),' '.join(tokens(alt)))
