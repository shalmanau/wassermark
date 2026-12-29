"""S51-A simulated groups from real bilingual atom sizes, and matched controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
import numpy as np

from ..prose_context.prepare import checked_rows, digest, XML_SHA
from ..semantic_s47.circle import length, phases, addresses
from ..semantic_s47.circle_run import original_questions, cuts as circle_cuts
from ..semantic_s47.focus_vectors import from_wmt
from .geometry import (centered, unit, norm, critical, signed_distance, cuts, sums, options,
                       evaluate_batch)

HERE=Path(__file__).resolve().parent
SEEDS=(2027,2039,2053)
ALPHAS=(.01,.001)
TRIALS=2048
METHODS=("radius","cosine","circle","words","short","fixed")


def articles(xml):
    if digest(xml)!=XML_SHA:
        raise ValueError("Unexpected WMT revision")
    docs=ET.parse(xml).findall(".//doc[@domain='news']")
    if len(docs)!=54:
        raise ValueError(len(docs))
    m=18
    for d in docs:
        source=d.findall("src/p/seg")
        valid=[bool(re.search(r'[.!?][»”"]?$',(p.text or '').strip())) for p in source]
        start=next((k for k in range(len(source)-m+1) if all(valid[k:k+m])),None)
        if start is None:
            continue
        ids=[t.attrib["id"] for t in source]
        fields=("src","ref[@translator='refA']","hyp[@system='GPT4-5shot']")
        texts=[checked_rows(d,f,ids)[start:start+m] for f in fields]
        yield d.attrib["id"],start,np.asarray(texts)


def lengths(texts):
    return (np.vectorize(length,otypes=[int])(texts),
            np.vectorize(lambda s:length(s,True),otypes=[int])(texts))


def raw_counts(z, k, p, ht, ct, n, short, fixed, sizes, ws):
    """One key batch with shared candidate generation and fixed thresholds."""
    requested=len(k)
    x=z[:,0]
    dot=k@x.T
    indexes={"fixed":np.full(requested,fixed,int),"cosine":(k@unit(x).T).argmax(axis=1)}
    # Circle and cap have different keys, consistent across the two thresholds.
    co=np.cos(p[1])@np.cos(p[0][:,0]).T
    si=np.sin(p[1])@np.sin(p[0][:,0]).T
    im=np.cos(p[1])@np.sin(p[0][:,0]).T - np.sin(p[1])@np.cos(p[0][:,0]).T
    indexes["circle"]=np.argmax((co+si)**2+im**2,axis=1)
    wc=ws[:,0]
    wdot=k @ wc.T
    data={}
    for pos,(a,tau) in enumerate(zip(ALPHAS,ht,strict=True)):
        d=signed_distance(dot,norm(x)[None,:],tau)
        w=signed_distance(wdot,norm(wc)[None,:],tau)
        indexes["words"]=w.argmax(axis=1)
        indexes["radius"]=d.argmax(axis=1)
        indexes["short"]=np.argmax(d[:,short],axis=1) if len(short) else None
        if len(short):
            indexes["short"]=short[indexes["short"]]
        for name in METHODS:
            idx=indexes[name]
            if idx is None:
                hits=np.zeros((len(k),z.shape[1]),bool)
                cert=np.zeros_like(hits)
            elif name=="circle":
                scores=abs(np.exp(1j*(p[0][idx]-p[1][:,None,:])).sum(axis=-1))
                hits=scores >= ct[pos]
                cert=np.zeros_like(hits)
            else:
                hit_source=ws if name=="words" else z
                hits,cert=evaluate_batch(hit_source[idx],k,tau)
            counts = dict(before=int(hits[:,0].sum()), both_all=int(hits.all(axis=1).sum()))
            for i in range(1,z.shape[1]):
                counts["after"+str(i)]=int(hits[:,i].sum())
                counts["both"+str(i)]=int((hits[:,0]&hits[:,i]).sum())
                if name!="circle":
                    counts["certificate"+str(i)]=int(cert[:,i].sum())
            counts["overlong"]=int((sizes[idx,0]>45).sum()) if idx is not None else 0
            counts["issued"]=len(k) if idx is not None else 0
            data[(name,str(a))]=counts
    return data


def assess(measure, words, group, id, fixed):
    n=measure.shape[-1]
    if np.any(measure[:,0]<=0) or np.any(words[:,0]<=0):
        raise ValueError("Empty source unit")
    missing=np.any((measure<=0)|(words<=0),axis=(0,2))
    if np.any(missing):
        measure[:,missing]=1
        words[:,missing]=1
    z=centered(np.log(measure))
    ws=centered(np.log(words))
    phi=phases(measure)
    ct=circle_cuts()[n]
    ht=[critical(n,a) for a in ALPHAS]
    short=np.flatnonzero(np.max(words[:,0],axis=1)<=45)
    out={}
    for seed in SEEDS:
        rng=np.random.default_rng([51001,group,id,n,seed])
        keys=unit(centered(rng.normal(size=(TRIALS,n))))
        phase_key=addresses(rng,TRIALS,n)
        acc={}
        for start in range(0,TRIALS,128):
            s=slice(start,start+128)
            batch=raw_counts(z,keys[s],(phi,phase_key[s]),ht,ct,n,short,fixed,words,ws)
            for k,ctt in batch.items():
                cache=acc.setdefault(k,{})
                for field,value in ctt.items():
                    cache[field]=cache.get(field,0)+value
        for (name,a),obj in acc.items():
            for i in np.flatnonzero(missing):
                for field in ("after"+str(i),"both"+str(i),"both_all"):
                    obj[field]=0
            out.setdefault(name,{}).setdefault(a,[]).append(obj)
    return dict(group=group,id=id,n=n,paths=len(measure),short_paths=int(len(short)),
                missing=missing.tolist(), fixed=fixed, counts=out)


def clean_alternatives(texts):
    counts, words=lengths(texts)
    choice=np.stack([counts[:,:,0].argmin(axis=1),counts[:,:,0].argmax(axis=1)],axis=1)
    keep=(np.arange(len(texts))[:,None],choice)
    return counts[keep],words[keep]


def aggregate(rows):
    result={}
    for method in METHODS:
        result[method]={}
        for a in ALPHAS:
            scores=[s for r in rows for s in r["counts"][method][str(a)]]
            info={}
            for field in scores[0]:
                if field=="overlong":
                    info[field]=float(np.mean([s[field]/(TRIALS*r["n"]) for r in rows
                           for s in r["counts"][method][str(a)]]))
                else:
                    info[field]=float(np.mean([s[field] for s in scores])/TRIALS)
            result[method][str(a)]=info
    return dict(documents=len(rows),scores=result)


def run(corpus):
    rows=[]
    for i,(name,start,rows_text) in enumerate(articles(corpus/"ru_en_all.xml")):
        counts,words=lengths(rows_text)
        for n in (6,9):
            c=cuts(2*n,n)
            fixed=int(np.flatnonzero((np.diff(c,axis=1)==2).all(axis=1))[0])
            rec=assess(sums(counts,c),sums(words,c),0,i,fixed)
            rows.append(dict(article=name,start=start,**rec))
        print("Grouped",i,name,flush=True)
    for group,docs in [(1,original_questions()),(2,dict(enumerate(from_wmt(corpus))))]:
        for id,doc in docs.items():
            counts,words=clean_alternatives(doc)
            for n in (6,min(9,len(doc))):
                rows.append(assess(options(counts[:n]),options(words[:n]),group,id,0))
    summary={}
    for group in range(3):
        for short in (True,False):
            unit=[r for r in rows if r["group"]==group and (r["n"]==6)==short]
            tag=("grouped","b2","p1")[group]+("_6" if short else "_long")
            summary[tag]=aggregate(unit)
            print(tag,[(k,round(v["0.01"]["both_all"]*100,3)) for k,v in summary[tag]["scores"].items()])
    return dict(seed=SEEDS,trials=TRIALS,alphas=ALPHAS,corpus_sha256=XML_SHA,
                method_names=METHODS,summary=summary,runs=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus",type=Path)
    cli.add_argument("--out",type=Path,default=HERE/"simulated.json")
    args=cli.parse_args()
    t=time.process_time()
    table=run(args.corpus)
    args.out.write_text(json.dumps(table,separators=(",",":"),ensure_ascii=False)+"\n")
    print("CPU",round(time.process_time()-t,3))
