"""S56-M3 controlled records. Emit aggregates only for the three synthetic fixtures."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import islice,product
import json
from math import log2,prod
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from wassermark.prose_variants import collect
from wassermark.wordcode import words
from .anchors import Reader, SIZE, TOTAL, bounds, parity_count, prepare, select
from .codec import counts
from .syntax import alternatives, distance

DIGEST="e2095b4845c06a63271fec8e0d369f165a148bb87f6913e42bffad82292481f6"
PATTERNS=re.compile(r'[«»“”"\'‘’]|\b(?:не|ни|никогда|ничего|без)\b',re.I)
BAD=re.compile(r", и |, а ещё |(?:сейчас|сегодня|теперь|в детстве|в юности|в молодости) также ",re.I)


def compose(s,slots):
    yield s
    for seq in islice(product(*(slot.variants for slot in slots)),256):
        pos=0
        pieces=[]
        for v,slot in zip(seq,slots,strict=True):
            pieces.extend([s[pos:slot.start],v])
            pos=slot.end
        alt="".join(pieces)+s[pos:]
        if alt!=s:
            yield alt


def forms(s,parser):
    same=[s]
    if PATTERNS.search(s):
        return {k:same for k in ("L","S","G","A","U")}
    lex=list(compose(s,collect(s)))
    dep=list(compose(s,parser.collect(s)))
    gen=[v.text for v in alternatives(s)]
    all_forms,strict=[],[]
    for v in dict.fromkeys(lex+dep):
        for option in alternatives(v):
            out=option.text
            all_forms.append(out)
            if not option.cost or not BAD.search(out):
                strict.append(out)
    return dict(L=lex,S=dep,G=gen,A=strict,U=all_forms)


def options(s,values):
    base=words(s)
    digits=re.findall(r"\d+",s)
    result=[]
    seen=set()
    for t in values:
        seq=tuple(words(t))
        if not seq or seq in seen or re.findall(r"\d+",t)!=digits:
            continue
        seen.add(seq)
        result.append(dict(text=t,cost=distance(base,seq)))
    if not result or result[0]["text"]!=s:
        raise ArithmeticError("lost unchanged draft")
    return result


def summarize(rows,mode="pair"):
    size=prod(map(len,rows))
    budget=sum(len(words(r[0]["text"])) for r in rows)//4
    limited=counts(rows,budget)
    n=parity_count(rows,budget,mode) if size<=200000 else None
    result=dict(variants=sum(map(len,rows)),raw=size,raw_bits=log2(size),budget=budget,limited=limited,
                vectors=n,upper={str(t):min(1.,limited*t/SIZE) for t in (1,65)})
    if n is not None:
        result["ideal"]={str(t):bounds(n,t) for t in (1,65)}
    trials=[]
    for seed in (2027,2039,2053):
        m=Reader(np.random.default_rng([56,seed]).bytes(32),mode)
        start=perf_counter()
        search=prepare(rows,m,budget)
        single=select(m,rows,search,budget,16,0x6875,priority=False)
        priority=select(m,rows,search,budget,16,0x6875)
        trials.append(dict(seed=seed,arbitrary=single and single["cost"],priority=priority and priority["cost"],
                           trimmed=search[-1],seconds=perf_counter()-start))
    result["trials"]=trials
    return result


def process(text,parser):
    start=perf_counter()
    parts=re.split(r"(?<=[.!?])\s+",text.strip())
    if not all(words(s) for s in parts) or len(parts)<2:
        raise ValueError("subject to review")
    variants=[forms(s,parser) for s in parts]
    grids={k:[options(s,r[k]) for s,r in zip(parts,variants,strict=True)] for k in variants[0]}
    grids["fixed"]=[[v for v in row if words(v["text"])[-1]==words(row[0]["text"])[-1]] for row in grids["A"]]
    seconds=perf_counter()-start
    output={k:summarize(g) for k,g in grids.items()}
    output["single"]=summarize(grids["A"],"single")
    return dict(words=len(words(text)),seconds=seconds,sets=output)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("parser",type=Path)
    args=parser.parse_args()
    from research.prose_variants.syntax import Syntax
    syntax=Syntax(args.parser)
    directory=Path(__file__).parent
    data=(directory.parent/"prose_variants"/"withheld.json").read_bytes()
    if sha256(data).hexdigest()!=DIGEST:
        raise ValueError("fixed synthetic inputs required")
    results={}
    for item in json.loads(data):
        result=results[item["id"]]=process(item["text"],syntax)
        print(item["id"],result["words"],{k:(r["raw"],r["limited"],r["vectors"]) for k,r in result["sets"].items()})
    record=dict(profile="S56-M3",nominal=TOTAL/SIZE,digest=DIGEST,results=results)
    (directory/"m3.json").write_text(json.dumps(record,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
