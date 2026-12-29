"""S23a. Same codebook with and without event alignment, plus an eligible null."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations,permutations
import json
from math import comb
from pathlib import Path
import time
import numpy as np
from scipy.stats import binomtest

from wassermark import entities as old
from wassermark.event_code import EventKey,EventCode,extract_bytes,Q,rs
from wassermark.event_text import EventText,render,extract,terms

KEYS=(632853,632857,632861)
MESSAGES=[None,b'\0',b'\1',b'\x80',b'\xff',*(v.to_bytes(2,'big') for v in (0,1,2026,32768,65535))]
LEVELS=(.001,.01)


def unordered(reader,rows):
    """S17-R with F79, a 79-step allocation and updated q, on these exact inputs."""
    ys=[set() for _ in range(6)]
    sizes=[]
    for a in range(3):
        part={row[a] for row in rows if row[a] is not None}
        sizes.append(len(part))
        for x in part:
            t=reader.watch[2][a][x]
            if t:
                ys[t[0]].add(t[1])
    if sum(map(bool,ys))<4:
        return None,1.
    scored=Counter()
    for slot in old.entity_rs._proposals(ys):
        n=sum(y in ys[t] for t,y in enumerate(rs.encode(2,slot)))
        if n>=4:
            scored[slot]=n
    choices=scored.most_common(2)
    if not choices or len(choices)>1 and choices[1][1]==choices[0][1]:
        return None,1.
    index,hits=choices[0]
    p=old.tail_count(tuple(sizes),hits,Q)*rs.SIZES[2]/comb(Q,2)**3
    return extract_bytes(index),min(1.,p)


def erase_and_change(rows,i,j,x):
    seq=list(sum(rows,()))
    seq[i]=None
    seq[j]=x
    return tuple(seq[:3]),tuple(seq[3:])


def table(out):
    reader=EventCode(EventKey.demo(632851),version='a')
    started=time.process_time()
    seen=set()
    for i in range(rs.SIZES[2]):
        data=extract_bytes(i)
        rows=reader.encode(data)
        assert tuple(sorted(rows)) not in seen
        seen.add(tuple(sorted(rows)))
        for candidate in (rows,rows[::-1]):
            r=reader.read(candidate)
            assert r.detected and r.data==data
    print("full",len(seen),time.process_time()-started,flush=True)
    stats=[]
    for seed in KEYS:
        reader=EventCode(EventKey.demo(seed),version='a')
        counts=defaultdict(Counter)
        times=[]
        for data in MESSAGES:
            rows=reader.encode(data)
            def process(label,observed):
                t=time.process_time_ns()
                got=reader.read(observed)
                times.append((time.process_time_ns()-t)/1.e6)
                code,p=unordered(reader,observed)
                for a in LEVELS:
                    c=counts[label,a]
                    c["n"]+=1
                    c["aligned"]+=got.detected and got.data==data
                    c["aligned_wrong"]+=got.detected and got.data!=data
                    c["unordered"]+=p<=a and code==data
                    c["unordered_wrong"]+=p<=a and code!=data
                    c["all_six"]+=all(None not in row for row in observed) and set(observed)==set(rows)
            process("original",rows)
            for i,j in combinations(range(6),2):
                process("two_gone",erase_and_change(rows,i,j,None))
            for i,j in permutations(range(6),2):
                for x in range(Q):
                    if x==rows[j//3][j%3]:
                        continue
                    process("one_each",erase_and_change(rows,i,j,x))
            for col in range(3):
                swapped=tuple(tuple(rows[j^(col==a)][a] for a in range(3)) for j in range(2))
                process("swap",swapped)
        ms=np.percentile(times,[50,95,99]).tolist()
        stats.append(dict(seed=seed,ms=ms,metrics=[dict(kind=k,alpha=a,**dict(c)) for (k,a),c in counts.items()]))
        print(seed,ms,dict(counts['one_each',.001]),flush=True)
    out.write_text(json.dumps(dict(unique=len(seen),rows=stats),indent=2)+"\n")


def null(out):
    rng=np.random.default_rng(632863)
    data=[]
    for j in range(12000):
        vals=list(sum(tuple(zip(*(rng.choice(Q,2,replace=False).tolist() for _ in range(3)),strict=True)),()))
        vals[int(rng.integers(6))]=None
        rows=(tuple(vals[:3]),tuple(vals[3:]))
        text=render(rows,("ru","en")[j%2])
        assert extract(text)==rows
        data.append(text)
    result=[]
    for seed in KEYS:
        c=EventText(EventKey.demo(seed),version="a")
        ms=[]
        count=0
        for text in data:
            t=time.process_time_ns()
            z=c.detect(text)
            ms.append((time.process_time_ns()-t)/1.e6)
            # Plan accepts this input shape at both levels, with the same radius.
            assert z.observed==5 and (not z.detected or z.p<=.001)
            count+=z.detected
        n=len(data)
        row=dict(seed=seed,n=n,count=count,ci=list(binomtest(count,n).proportion_ci()),
                 adjusted=[min(1.,6*binomtest(count,n,a,alternative='greater').pvalue) for a in LEVELS],
                 ms=np.percentile(ms,[50,95,99]).tolist())
        result.append(row)
        print(row,flush=True)
    out.write_text(json.dumps(result,indent=2)+"\n")


def text_run(out):
    report=[]
    for lang in ('ru','en'):
        for seed in KEYS:
            reader=EventText(EventKey.demo(seed),version='a')
            counts=defaultdict(Counter)
            ms=[]
            failures=[]
            for data in MESSAGES:
                rows=reader.encode(data)
                def score(label,body,expected=True):
                    t=time.process_time_ns()
                    hit=reader.detect(body)
                    ms.append((time.process_time_ns()-t)/1.e6)
                    c=counts[label]
                    c["n"]+=1
                    c["correct"]+=hit.detected and hit.data==data
                    c["wrong"]+=hit.detected and hit.data!=data
                    c["refused"]+=not hit.detected
                    if expected!=(hit.detected and hit.data==data) and len(failures)<5:
                        failures.append([label,body])
                t=render(rows,lang)
                score("original",t)
                score("reversed",render(rows[::-1],lang))
                score("retyped","   ".join(t.replace(".","").upper().replace("Ё","Е").split()))
                score("unrelated",t.replace("shop","store").replace("отдел","пункт"))
                score("negation",t.replace(" orders "," does not order ").replace(" заказывает "," не заказывает "))
                for col in range(3):
                    swap=tuple(tuple(rows[j^(col==a)][a] for a in range(3)) for j in range(2))
                    score("swapped",render(swap,lang),False)
                for i,j in combinations(range(6),2):
                    score("two_gone",render(erase_and_change(rows,i,j,None),lang))
                for i,j in permutations(range(6),2):
                    for tag,x in (("alternative",(rows[j//3][j%3]+1)%Q),("copied",rows[1-j//3][j%3])):
                        score(tag,render(erase_and_change(rows,i,j,x),lang))
            report.append(dict(seed=seed,lang=lang,ms=np.percentile(ms,[50,95,99]).tolist(),
                   metrics={k:dict(c) for k,c in counts.items()},failures=failures))
            print(seed,lang,len(failures),flush=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('table','text','null'))
    p.add_argument('out',type=Path)
    a=p.parse_args()
    {'table':table,'null':null,'text':text_run}[a.mode](a.out)
