"""S69b limits and observations. No data needed outside this folder for recheck."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
from pathlib import Path
import random
import resource
import time

from . import typed as t
from .audit import ball, judgement, load
from .geo_answer import extract, KEYS, tokens
from .geo_trial import cases, dump, JUDGES, QUESTIONS


def prices(g=59):
    rows=[]
    for a in range(6):
        for b in range(6):
            for r in range(min(a,b)+1):
                h=(g-a-b+r,a-r,b-r,r)
                p=t.price(h)
                if p:
                    rows.append(dict(left=a,right=b,whole=r,
                                     counts=[t.overlap(k,h) for k in (6,8)],
                                     probability=float(p),exact=str(p)))
    return sorted(rows,key=lambda x:-x["probability"])


def tiny(g=5):
    count=0
    all_ids=range(1,2*g+1)
    for k in (4,6):
        pred=Counter()
        for v in combinations(all_ids,k):
            x=frozenset(v)
            if t.orbit(x,g)==t.legal(k,g):
                pred.update(ball(x,g))
        for j in range(2*g+1):
            for v in combinations(all_ids,j):
                y=frozenset(v)
                assert pred[y]==t.overlap(k,t.orbit(y,g))
                count+=1
    return count


def controls(index):
    rows=[]
    for seed in range(69691,69694):
        book=t.Book(index,seed)
        rng=random.Random(200000+seed)
        for k in t.c.SHORT:
            hits=0
            for _ in range(4096):
                pair,*singles=rng.sample(range(59),k-1)
                left=singles[:k//2-1]
                right=singles[k//2-1:]
                y={2*pair+1,2*pair+2,*(2*x+1 for x in left),*(2*x+2 for x in right)}
                assert t.orbit(y)==t.legal(k)
                hits+=book.read(y) is not None
            rows.append(dict(seed=seed,k=k,n=4096,hits=hits,
                             expectation=4096*float(t.price(t.legal(k)))))
    return rows


def numerical(folder):
    result=dict(prices=prices(),previous=prices(58)[0],toy=tiny())
    assert result["prices"][0]["probability"] < .001 < result["previous"]["probability"]
    start=time.process_time()
    idx=t.Index()
    result["setup_cpu"]=time.process_time()-start
    result["bytes"]=idx.table.nbytes
    ranks={}
    for k,m in t.c.SHORT.items():
        total=idx.total(k)
        assert int(idx.table[0,k//2-1,k//2-1,1].sum())==t.size(k)
        for rank in (0,m-1,total-1):
            assert idx.rank(idx.unrank(k,rank))==rank
        ranks[k]=total
    result["ranks"]=ranks
    observations=Counter()
    docs=[]
    for key,i,raw,k,x,lang,text in cases(idx):
        assert extract(text)==x, key
        assert extract(" ".join(reversed(tokens(text))))==x
        book=t.Book(idx,69600+i)
        docs.append((book,text,raw))
        if lang=="ru":
            for y in ball(x):
                got=book.read(y)
                assert got and got.raw==raw and got.recovered==x
                observations[f"{k}:minus{len(x-y)}_plus{len(y-x)}"]+=1
    start=time.process_time()
    for _ in range(20):
        for book,text,raw in docs:
            assert book.read(extract(text)).raw==raw
    result["read_ms"]=1000*(time.process_time()-start)/(20*len(docs))
    result["controls"]=controls(idx)
    result["observations"]=observations
    result["rss_kb"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dump(folder/"geo_numerical.json",result)
    print(result["prices"][0],ranks,observations,result["controls"])


def read_mask(folder):
    manual,marian,meta={},{},{}
    for judge in JUDGES:
        path=folder/"blind"/judge/"grades.json"
        keys=load(folder/"blind"/(judge+".json"))
        meta[judge]=hashlib.sha256(path.read_bytes()).hexdigest()
        grades=load(path)
        assert len(grades)==4 and [x["id"] for x in grades]==list(range(1,5))
        for key,row in zip(keys, grades, strict=True):
            manual[key]=dict(judge=judge,**row)
    for lang in QUESTIONS:
        data=load(folder/f"marian-{lang}.json")
        meta[lang]=data["meta"]
        marian.update(data["outputs"])
    assert len(manual)==12 and len(marian)==48
    return manual,marian,meta


def remove_first(text):
    ws=tokens(text)
    for i,w in enumerate(ws):
        if w in KEYS:
            del ws[i]
            return extract(" ".join(ws))
    return frozenset()


def score(manual,marian):
    idx=t.Index()
    aggr,records={},[]
    for key,i,raw,k,x,lang,text in cases(idx):
        b=t.Book(idx,69600+i)
        row=dict(key=key,seed=69600+i,raw=raw.hex(),ids=sorted(x),lang=lang,source=text,
                 marian=marian[key])
        channels=["marian"]
        if key in manual:
            row.update(manual[key])
            channels+=["retell","translated"]
            if row["grade"]=="1111":
                aggr.setdefault("quality",Counter())[str(k)]+=1
        row["checks"]={}
        for channel in channels:
            y=extract(row[channel])
            m=judgement(y,x,b,raw)
            dl=judgement(remove_first(row[channel]),x,b,raw)
            m.update(delete_first=dl["correct"],delete_wrong=dl["wrong"])
            row["checks"][channel]=m
            tgt=channel+"-"+str(k)+("-"+lang if channel=="marian" else "")
            a=aggr.setdefault(tgt,Counter())
            a["n"]+=1
            a.update({name:int(v) for name,v in m.items() if isinstance(v,bool)})
        records.append(row)
    for name,d in sorted(aggr.items()):
        print(name,dict(d))
    return records,aggr


def recheck(folder):
    obs=load(folder/"geo_outputs.json")
    manual={r["key"]:{v:r[v] for v in ("id","judge","grade","note","retell","translated")}
            for r in obs if "judge" in r}
    marian={r["key"]:r["marian"] for r in obs}
    assert len(manual)==12 and len(marian)==48
    rows,aggr=score(manual,marian)
    assert rows==obs and aggr==load(folder/"geo_summary.json")["results"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--translations",type=Path)
    p.add_argument("--recheck",action="store_true")
    args=p.parse_args()
    if args.recheck:
        recheck(args.out)
    elif args.translations:
        manual,marian,meta=read_mask(args.translations)
        rows,aggr=score(manual,marian)
        dump(args.out/"geo_outputs.json",rows)
        dump(args.out/"geo_summary.json",dict(meta=meta,results=aggr))
    else:
        numerical(args.out)
