"""Directed order-price pilot on three locked synthetic S56 development inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from wassermark.wordcode import words
from .anchors import bounds
from .combine import DIGEST
from .order import Law,case
from .priced import PricedReader,ResourceLimit,cardinality,prepare,select
from .trees import TreeEditor


HERE=Path(__file__).parent
SEEDS=(2027,2039,2053)
POSSESSIVE={"его","ее","её","их"}
RELATIVE={"который","где","когда","куда","откуда","поскольку","чей"}


def constraints(nodes):
    """Preserve fragile adjacent groups regardless of the structural head."""
    fixed=Counter()
    for i,node in enumerate(nodes):
        token=node.text.casefold()
        after=nodes[i+1] if i+1<len(nodes) else None
        before=nodes[i-1] if i else None
        if after and (node.pos=="ADP" or token in POSSESSIVE
                or node.pos=="NOUN" and after.pos in ("NOUN","PROPN") and case(after)=="Gen"):
            fixed[token,after.text.casefold()]+=1
        if before and before.text=="," and node.lemma in RELATIVE:
            fixed[",",token]+=1
    return fixed


def fits(old,new,fixed):
    if not new:
        return False
    pairs=Counter((a.text.casefold(),b.text.casefold()) for a,b in zip(new,new[1:]))
    if fixed-pairs:
        return False

    def elevated(seq):
        return Counter(n.text.casefold() for i,n in enumerate(seq) if n.pos=="PRON"
                       and n.rel=="nsubj" and 0<=n.head<i)

    def names(seq):
        return Counter((a.text,b.text) for a,b in zip(seq,seq[1:]) if a.pos==b.pos=="PROPN")
    return not(elevated(new)-elevated(old) or names(new)-names(old))


def filter_groups(editor,groups,law):
    output=[]
    removed=0
    for group in groups:
        source=editor.parse(group[0]["text"])
        reference=law.price(source)
        fixed=constraints(source)
        approved=[]
        for i,v in enumerate(group):
            text=v["text"]
            seq=editor.parse(text)
            if i and (not source or not fits(source,seq,fixed)):
                removed+=1
                continue
            penalty=2*int(v["weight"]-v["cost"]>=2)
            price=round(100*(.5*v["cost"]+penalty+max(0.,law.price(seq)-reference)))
            approved.append(dict(v,price=price))
        if not approved or approved[0]["price"]!=0 or approved[0]["cost"]!=0:
            raise ArithmeticError("the unchanged option must survive")
        output.append(approved)
    return output,removed


def capacity(rows,budget,words):
    limits={}
    for title,cap in (("edits",None),("style",15*words)):
        lo=cardinality(rows,budget,cap)
        hi=cardinality(rows,budget,cap,False)
        if not 1<=lo<=hi:
            raise ArithmeticError("invalid private-coordinate bounds")
        limits[title]=dict(lo=lo,hi=hi,ideal={str(t):[bounds(lo,t)[0],bounds(hi,t)[1]]
                                               for t in (1,8,65,1032)})
    return limits


def search_case(rows,budget,seed,arm,wide):
    key=np.random.default_rng([56,seed]).bytes(32)
    reader=PricedReader(key,wide=wide)
    start=perf_counter()
    try:
        index=prepare(rows,reader,budget,weighted=(arm=="price"))
    except ResourceLimit:
        return dict(resource_limit=True,seconds=perf_counter()-start)
    out={}
    for priority,name in ((True,"pair"),(False,"ordinary")):
        result=select(reader,rows,index,budget,16,0x6875,priority)
        if result is None:
            out[name]=None
        else:
            detected=reader.detect(result["text"])
            if detected!=(16,0x6875):
                raise ArithmeticError("read-back mismatch")
            out[name]={k:result[k] for k in ("cost","price","choices")}
    return dict(resource_limit=False,seconds=perf_counter()-start,**out)


def measure(text,parser,law):
    start=perf_counter()
    editor=TreeEditor(parser)
    arrays=editor.sets(text)
    groups,removed=filter_groups(editor,arrays["N"],law)
    parse=perf_counter()-start
    length=len(words(text))
    budget=length//4
    stats=capacity(groups,budget,length)
    capacity_time=perf_counter()-start-parse
    output={}
    for wide,name in ((True,"one"),(False,"tenth")):
        output[name]={}
        for seed in SEEDS:
            variants={arm:search_case(groups,budget,seed,arm,wide) for arm in ("distance","price")}
            if not any(row["resource_limit"] for row in variants.values()):
                for key in ("pair","ordinary"):
                    a,b=[row[key] for row in variants.values()]
                    if (a is None)!=(b is None) or a and (a["cost"]>b["cost"] or a["price"]<b["price"]):
                        raise ArithmeticError("nonoptimal pairing")
            output[name][str(seed)]=variants
    return dict(words=length,retained=sum(map(len,groups)),removed=removed,capacity=stats,
                parse=round(parse,4),counting=round(capacity_time,4),total=round(perf_counter()-start,4),
                trials=output),groups


def run(parser_path,law_path):
    from research.prose_variants.syntax import Syntax
    start=perf_counter()
    raw=(HERE.parent/"prose_variants"/"withheld.json").read_bytes()
    if sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("fixed development items only")
    law,source=Law.load(law_path)
    parser=Syntax(parser_path)
    out={"profile":"S56-M5","sha256":DIGEST,"law":source,"load":round(perf_counter()-start,4),"items":[]}
    cases=[]
    for item in json.loads(raw):
        result,groups=measure(item["text"],parser,law)
        out["items"].append(dict(id=item["id"],**result))
        print(item["id"],result["capacity"],result["total"],flush=True)
        for seed,trials in result["trials"]["one"].items():
            for arm,trial in trials.items():
                if not trial.get("pair"):
                    continue
                choices=trial["pair"]["choices"]
                text=" ".join(row[j]["text"] for row,j in zip(groups,choices,strict=True))
                cases.append(dict(id=item["id"],seed=int(seed),arm=arm,source=item["text"],candidate=text))
    out["rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (HERE/"m5.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    primary=[v for v in cases if v["arm"]=="price"]
    print("Technical primary:",len(primary),"of 9, distinct documents:",len({r["id"] for r in primary}))
    return cases


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parser",type=Path)
    p.add_argument("law",type=Path)
    p.add_argument("--scratch",type=Path,help="Local synthetic review packet before masking")
    args=p.parse_args()
    cases=run(args.parser,args.law)
    if args.scratch is not None:
        args.scratch.write_text(json.dumps(cases,indent=2,ensure_ascii=False)+"\n")
