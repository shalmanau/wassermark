"""Measure the additional insertion branch, including duplicate facts and lexical events."""
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from wassermark.event_code import EventKey,EXTENDED as Q,plan,rs
from wassermark.event_text import EventText,_WORD
from wassermark import event_extra as lex

KEYS=(633611,633613,633617)


def sample(reader,rows):
    start=time.process_time_ns()
    hit=reader.read(rows)
    ms=(time.process_time_ns()-start)/1e6
    return hit,ms


def status(hit,data,n):
    if not hit.detected:
        return 'refused'
    return 'correct' if hit.data==data and hit.size==n else 'wrong'


def trials(n,seed):
    r=EventText(EventKey.demo(seed,q=Q),version='insert')
    gen=np.random.default_rng([633619,seed,n])
    counts=Counter()
    times=[]
    k=(3*n-rs.DIM[n])//3
    for i in range(500):
        width=i%(n+1)
        data=gen.bytes(width) if width else None
        original=r.encode(data,n=n)
        rows=list(original)
        for j in range(k):
            if (i+j)%3==0:
                rows.append(original[int(gen.integers(n))])
            else:
                rows.append(tuple(map(int,gen.integers(Q,size=3))))
        for j in range((0,1,2,7,60)[i%5]):
            row=[None]*3
            for role in gen.permutation(3)[:int(gen.integers(1,3))]:
                row[role]=int(gen.integers(Q))
            rows.append(tuple(row))
        gen.shuffle(rows)
        hit,ms=sample(r,rows)
        counts['insert_'+status(hit,data,n)]+=1
        times.append(ms)
        # With these *same* rows/fields, read using only the ordinary test.
        s=sum(x is not None for row in rows for x in row)
        options,cost=plan(len(rows),s,'insert')
        found=set((m,z) for m,e in options for z,_ in r._read(rows,m,s,e)) if cost<=.001 else set()
        counts['ordinary_'+('correct' if found=={(n,slot(data))} else 'wrong' if len(found)==1 else 'refused')]+=1
    return dict(n=n,extra=k,seed=seed,counts=dict(counts),ms=np.percentile(times,[50,95,99]).tolist())


def slot(data):
    return 0 if data is None else sum(256**j for j in range(len(data)))+int.from_bytes(data,'big')


def texts(n,lang):
    counts=Counter()
    times=[]
    failures=[]
    length=(3*n-rs.DIM[n])//2
    for j,key in enumerate(KEYS):
        rng=np.random.default_rng([633619,key,n])
        data=rng.bytes(n)
        reader=EventText(EventKey.demo(key,q=Q),version='insert')
        body=reader.write(data,lang=lang,n=n)
        rows=reader.encode(data,n=n)
        def trial(name,edited):
            start=time.process_time_ns()
            hit=reader.detect(edited)
            times.append((time.process_time_ns()-start)/1e6)
            result=status(hit,data,n)
            counts[name+'_'+result]+=1
            if result!='correct' and len(failures)<4:
                failures.append([name,edited,result])
        field="form" if lang=="ru" else "en"
        variants=[lex.vocabulary()[role][(rows[0][role]+1)%Q][field] for role in range(3)]
        variants+=["теперь","и"] if lang=="ru" else ["now","and"]
        tokens=list(_WORD.finditer(body))
        for t in tokens:
            left,right=body[:t.start()],body[t.end():]
            trial("del",left+right)
            for v in variants:
                trial("sub",left+v+right)
                trial("ins",left+v+" "+body[t.start():])
        for v in variants:
            trial("ins",body+" "+v+".")
        # Each substitution changes a real ID of a different event, sometimes duplicating an ID.
        for i in range(100):
            new=[list(row) for row in rows]
            for a in rng.permutation(n)[:length]:
                role=int(rng.integers(3))
                new[a][role]=rows[(a+1)%n][role] if i%2 else (rows[a][role]+1+int(rng.integers(Q-1)))%Q
            trial('several',lex.render(new,lang))
    return dict(n=n,lang=lang,edits=int(length),counts=dict(counts),failures=failures,ms=np.percentile(times,[50,95,99]).tolist())


def run(filename=None):
    data={}
    for n in range(2,9):
        plain=[trials(n,seed) for seed in KEYS]
        words=[texts(n,lang) for lang in ('ru','en')]
        data[n]=dict(numeric=plain,words=words)
        print(n,plain[0]['counts'],words[0]['counts'],round(max(row['ms'][1] for row in plain+words),2),flush=True)
    (Path(filename) if filename else Path(__file__).with_suffix('.json')).write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    import sys
    run(*sys.argv[1:])
