"""Diagnostics specified after the primary result in GEOGRAPHY.md."""

import argparse
from collections import Counter
import math
from pathlib import Path
import random

from . import typed as t
from .audit import judgement, load
from .geo_answer import extract, tokens
from .geo_audit import remove_first
from .geo_trial import cases, dump


def quote_free():
    for key,i,raw,k,x,lang,text in cases():
        if lang=="en":
            clean=text.replace("“","").replace("”","")
            assert tokens(clean)==tokens(text) and clean!=text
            yield key,i,raw,k,x,lang,clean


def score(marian):
    summary={}
    obs=[]
    idx=t.Index()
    here=Path(__file__).parent
    original={r["key"]:r for r in load(here/"geo_outputs.json")}
    for key,i,raw,k,x,lang,source in quote_free():
        out=marian[key]
        book=t.Book(idx,69600+i)
        j=judgement(extract(out),x,book,raw)
        later=judgement(remove_first(out),x,book,raw)
        j.update(delete_first=later["correct"],delete_wrong=later["wrong"])
        before=original[key]["checks"]["marian"]["correct"]
        row=dict(key=key,source=source,translated=out,before=before,checks=j)
        obs.append(row)
        s=summary.setdefault(str(k),Counter())
        s["n"]+=1
        s["recovered"]+=not before and j["correct"]
        s["lost"]+=before and not j["correct"]
        s.update({name:int(v) for name,v in j.items() if isinstance(v,bool)})
    return obs,summary


def negative(n=65536):
    rng=random.Random(169889)
    book=t.Book(t.Index(),69889)
    data={}
    for k in (6,8):
        hits=0
        for _ in range(n):
            perm=list(range(59))
            rng.shuffle(perm)
            values={2*perm[0]+1,2*perm[0]+2}
            for j in range(1,k-1):
                values.add(2*perm[j]+(1 if j<k//2 else 2))
            assert t.orbit(values)==t.legal(k)
            hits += book.read(values) is not None
        p=float(t.price(t.legal(k)))
        data[str(k)]=dict(n=n,hits=hits,expected=p*n,sd=math.sqrt(n*p*(1-p)))
    return data


def check(target):
    obj=load(target)
    texts={r["key"]:r["translated"] for r in obj["records"]}
    rows,summary=score(texts)
    assert rows==obj["records"] and summary==obj["summary"]
    assert negative()==obj["negative"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--recheck",action="store_true")
    args=p.parse_args()
    if args.recheck:
        check(args.target)
    elif args.weights:
        from research.semantic_s64.trial import translate
        translate(args.weights,args.target,"en",cases=quote_free)
    else:
        dat=load(args.target)
        rows,summary=score(dat["outputs"])
        neg=negative()
        output=Path(__file__).with_name("geo_extra.json")
        dump(output,dict(meta=dat["meta"],records=rows,summary=summary,negative=neg))
        print(summary,neg)
