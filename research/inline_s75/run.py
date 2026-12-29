"""Technical replay. No additional language-model judgments or generation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
from statistics import median, mean
from time import process_time

import numpy as np

from research.inline_s70.audit import variants
from research.phrase_s65.patches import sentences
from research.phrase_s65.run import inputs
from research.phrase_s65.transfer import filtered
from research.phrase_s65.engine import R
from wassermark.wordcode import words
from .law import split, bounds, census, certificate
from .reader import Book, Option, METHODS, P, M, HU, read, render, minimum, meet, demo_shift

HERE = Path(__file__).parent
SEEDS = range(75001,75013)


def load(branch,name):
    return json.loads((HERE.parent/branch/name).read_text())


def records():
    known = {d["id"]:d["all"] for d in load("phrase_s65","c_results.json") if d["arm"]=="C"}
    for i,text,seq,patches in inputs():
        c = known[i]
        rows = [[Option(v.seq,v.text,v.edits) for v in group] for group in filtered(seq,patches)[0]]
        yield "C",i,text,rows,c["formal"],c["complete"]["shifts"]["one"]/R
    for d,entry in zip(load("inline_s70","source.json"),load("inline_s70","new.json"),strict=True):
        assert d["id"]==entry["id"]
        c = entry["P"]
        ops = c["interventions"]
        rows = []
        for j,s in enumerate(sentences(d["text"])):
            opts = variants(s,[x for x in ops if x[0]==j])
            rows.append([Option(seq,t,edits) for seq,(t,edits,_) in opts.items()])
        ref = c["channel"]
        assert ref["formal"]==ref["examined"]
        yield "P",d["id"],d["text"],rows,ref["formal"],ref["one"]["mass"]/R


def dry_structure(rows):
    assert all(len(set(v.seq for v in row))==len(row) for row in rows)
    costs = [[v.edits for v in row] for row in rows]
    assert all(min(group)==0 for group in costs)
    return costs


def attempt(mode,seed,rows,budget,cut):
    start = process_time()
    z = demo_shift(seed)
    target = (HU-z)%P
    book = Book(mode,seed)
    answer = meet(book,rows,budget,cut,target)
    writer = process_time()-start
    distance,path = answer if answer is not None else (None,None)
    check = None
    if path:
        text = render(rows,path)
        start = process_time()
        assert read(text,mode,seed,z)==HU
        check = process_time()-start
        assert read(" ".join(text.upper().split()),mode,seed,z)==HU
        assert sum(row[j].edits for row,j in zip(rows,path,strict=True))==distance
    start = process_time()
    direct = minimum(book,rows)
    expected = int(direct[target])
    assert (expected if expected<=budget else None)==distance
    mass = int(np.count_nonzero(direct<=budget))
    return dict(seed=seed,shift=z,reached=mass,edits=distance,path=path,
                writer_ms=round(writer*1000,3),
                read_ms=round(check*1000,3) if check is not None else None,
                check_ms=round((process_time()-start)*1000,3))


def document(arm,i,text,rows,n,baseline):
    costs = dry_structure(rows)
    budget = len(words(text))//4
    graph = split(costs,budget)
    assert graph["n"]==n
    info = bounds(P,**graph)
    runs = {mode:[attempt(mode,seed,rows,budget,graph["cut"]) for seed in SEEDS]
            for mode in METHODS}
    print(arm,i,n,[(m,round(mean(v["reached"]/P for v in row),5),
                     round(median(v["writer_ms"] for v in row),2)) for m,row in runs.items()],
          flush=True)
    return dict(arm=arm,id=i,words=len(words(text)),widths=list(map(len,rows)),
                budget=budget,graph=graph,estimate=info,whole=baseline,runs=runs)


def summarize(data):
    out = {}
    for arm in ("C","P"):
        group = [d for d in data if d["arm"]==arm]
        stats = {"whole":mean(d["whole"] for d in group),
                 "ideal_lower":mean(d["estimate"]["lower"] for d in group),
                 "ideal_upper":mean(d["estimate"]["upper"] for d in group)}
        for mode in METHODS:
            runs = [r for d in group for r in d["runs"][mode]]
            ok = [r for r in runs if r["edits"] is not None]
            stats[mode] = dict(mean_fraction=mean(r["reached"]/P for r in runs),
                               successes=len(ok),all=len(runs),
                               median_cpu_ms=median(r["writer_ms"] for r in runs),
                               median_read_ms=median(r["read_ms"] for r in ok) if ok else None,
                               median_edits=median(r["edits"] for r in ok) if ok else None)
        out[arm] = stats
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    start = process_time()
    data = [document(*d) for d in records()]
    exact = [dict(census(P,[k]*8),**certificate(P,[k]*4,[k]*4)) for k in range(3,7)]
    stats = summarize(data)
    print(json.dumps(stats))
    result = dict(technical=data,summary=stats,rectangle=exact,
                  cpu=round(process_time()-start,3),
                  memory_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
