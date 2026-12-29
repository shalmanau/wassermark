"""Measure the exact supported alphabet in the explicit agreed-format experiment."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter
import numpy as np

from wassermark.wordcode import words
from .agreed import Agreed,ALPHABETS,enumerate_labels,number
from .anchors import bounds,Reader
from .codec import SIZE
from .combine import DIGEST
from .m5 import HERE,SEEDS,filter_groups
from .neutral import tighten
from .order import Law
from .priced import cardinality,prepare,ResourceLimit
from .trees import TreeEditor


def limits(rows,budget,cap):
    lo=cardinality(rows,budget,cap)
    hi=cardinality(rows,budget,cap,False)
    estimates={}
    for fmt,M in ALPHABETS.items():
        t=SIZE//M
        estimates[fmt]=[bounds(lo,t)[0],bounds(hi,(SIZE+M-1)//M)[1]]
    return dict(lo=lo,hi=hi,ideal=estimates)


def trial(rows,budget,cap,seed,can_enumerate):
    key=np.random.default_rng([56,seed]).bytes(32)
    codec=Reader(key)
    start=perf_counter()
    try:
        index=prepare(rows,codec,budget)
    except ResourceLimit:
        return dict(seed=seed,resource=True),{}
    labels=enumerate_labels(codec,index,budget,cap) if can_enumerate else {}
    clean={}
    entry=dict(seed=seed,resource=False)
    for fmt in ALPHABETS:
        found=Agreed(key,fmt).choose(rows,index,budget,cap,b"hu")
        if can_enumerate and bool(found)!=(number(fmt,b"hu") in labels[fmt]):
            raise ArithmeticError("search and complete curve disagree")
        if found:
            clean[fmt]=found.pop("text")
        entry[fmt]=dict(support=len(labels[fmt]) if can_enumerate else None,hu=found)
    entry["seconds"]=round(perf_counter()-start,5)
    return entry,clean


def measure(row,parser,law):
    start=perf_counter()
    editor=TreeEditor(parser)
    text=row["text"]
    m5,_=filter_groups(editor,editor.sets(text)["N"],law)
    strict,fixed=tighten(editor,m5)
    words_n=len(words(text))
    budget=words_n//8
    cap=10*words_n
    result=dict(id=row["id"],words=words_n,budget=budget,cap=cap,grammar=round(perf_counter()-start,4),
                m5=limits(m5,budget,cap))
    cases=[]
    for arm,groups in (("fixed",fixed),("strict",strict)):
        stats=limits(groups,budget,cap)
        stats["n"]=[len(g) for g in groups]
        stats["keys"]=[]
        for seed in SEEDS:
            details,success=trial(groups,budget,cap,seed,stats["hi"]<=200000)
            stats["keys"].append(details)
            if "latin2" in success:
                cases.append(dict(document=row["id"],source=text,candidate=success["latin2"],arm=arm,seed=seed))
        result[arm]=stats
    result["seconds"]=round(perf_counter()-start,4)
    return result,cases


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parser",type=Path)
    p.add_argument("law",type=Path)
    p.add_argument("--scratch",type=Path)
    args=p.parse_args()
    from research.prose_variants.syntax import Syntax
    start=perf_counter()
    raw=(HERE.parent/"prose_variants"/"withheld.json").read_bytes()
    if sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("fixed synthetic inputs required")
    law,source=Law.load(args.law)
    parser=Syntax(args.parser)
    out={"profile":"S56-M6","sha256":DIGEST,"law":source,"load":round(perf_counter()-start,4),"items":[]}
    all_cases=[]
    for item in json.loads(raw):
        record,cases=measure(item,parser,law)
        out["items"].append(record)
        all_cases.extend(cases)
        print(item["id"],record["strict"]["hi"],len(cases),record["seconds"],flush=True)
    out["rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (HERE/"m6.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    if args.scratch is not None:
        args.scratch.write_text(json.dumps(all_cases,indent=2,ensure_ascii=False)+"\n")
