"""S24. Compare protected channels at a common fixed grid of approved edits."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np

from wassermark.sentence_bytes import SentenceBytes
from wassermark.wordcode import words
from .channel import Reader
from .drafts import HERE,dump
from .internal import compact,material
from .judge import BIT
from .moments import moments
from .search import choices,Grid

SEEDS = (2027,2039,2053)
METHODS = ("S24","S12-A","S12-A5","S24-W","pair","lexical")


def draw_key(seed):
    return np.random.default_rng([624211,seed]).bytes(44)


def payload(j,b):
    v = int(np.random.default_rng([624209,j]).integers(65536))
    return v & ((1<<b)-1) if b else None


def build(method,key,alpha):
    if method in ("S12-A","S12-A5"):
        return SentenceBytes(key,alpha=alpha,symbol_bits=8 if method=="S12-A" else 5)
    return Reader(key,alpha=alpha,word_xor=method=="S24-W")


def validate(reader,text,b,v):
    # The independent text-only reader has already passed in Grid.write.
    # Now enumerate every possible symbol substitution with no boundary changes.
    seq = reader.symbols(text)
    for i,x in enumerate(seq):
        for y in range(32):
            if y!=x:
                hit = reader.read(seq[:i]+(y,)+seq[i+1:])
                if not hit.detected or hit.bits!=b or hit.value!=v:
                    raise ArithmeticError("one-symbol protection failure")
    return len(seq)*31


def outcomes(doc,method,seed,alpha,key_fn=draw_key,payload_fn=payload,chooser=choices,bits=None):
    key = key_fn(seed)
    reader = build(method,key,alpha)
    mode = method if method in ("lexical","pair") else "full"
    opts = chooser(doc,mode)
    start = time.process_time()
    n = len(opts)
    enabled = 1<=n<=32 and (
        bool(reader.active(n)) if isinstance(reader,Reader) else reader.rank_limit(n)>=reader.widths[0])
    grid = Grid(reader,doc,opts) if enabled else None
    prepared = time.process_time()-start
    for b in BIT:
        if bits is not None and b not in bits:
            continue
        if b==4 and isinstance(reader,SentenceBytes):
            continue
        v = payload_fn(doc["index"],b)
        row = dict(id=doc["id"],index=doc["index"],model=doc["model"],n=n,
                   method=method,seed=seed,alpha=alpha,b=b,v=v,
                   setup_ms=prepared*1000,search_ms=0.,success=False)
        center = grid.center(v,b) if enabled else None
        if not center:
            row.update(status="rank_or_length",lower=0,upper=0)
            yield row,None
            continue
        d = center[1]
        row.update(D=d,before=grid.before,counts=grid.counts)
        if isinstance(reader,Reader) and not reader.word_xor:
            stats = moments(grid.counts,d)
            row.update(lower=float(stats["lower"]),upper=float(stats["upper"]),
                       mean=float(stats["mean"]))
        start = time.process_time()
        w = grid.write(v,b)
        row["search_ms"] = 1000*(time.process_time()-start)
        if not w:
            row["status"] = "no_solution"
            yield row,None
            continue
        fresh = build(method,key,alpha)
        start = time.process_time()
        h = fresh.decode(w.text)
        row["read_ms"] = 1000*(time.process_time()-start)
        if not h.detected or h.bits!=b or h.value!=v:
            raise ArithmeticError("wrong full payload")
        row.update(status="ok",success=True,p=h.p,choices=w.choices,
                   changed=w.changed,edit=w.edit,words=len(words(doc["text"])),cost=w.cost)
        if isinstance(reader,Reader):
            row["substitutions"] = validate(fresh,w.text,b,v)
        yield row,w.text


def stats(records,methods=METHODS):
    result = []
    for m in methods:
        for alpha in (.001,.01):
            for b in BIT:
                for model in ("ar","fast","all"):
                    rows = [r for r in records if r["method"]==m and r["alpha"]==alpha and
                            r["b"]==b and (model=="all" or r["model"]==model)]
                    if not rows:
                        continue
                    good = [r for r in rows if r["success"]]
                    row = dict(method=m,b=b,alpha=alpha,model=model,N=len(rows),pass_count=len(good),
                        disabled=sum(r["status"]=="rank_or_length" for r in rows),
                        key_counts=[sum(r["seed"]==j for r in good) for j in SEEDS],
                        per_source=[sum(r["index"]==j for r in good) for j in
                                    sorted({r["index"] for r in rows})],
                        limited=sum(r.get("before")!=r.get("counts") for r in rows),
                        substitutions=sum(r.get("substitutions",0) for r in good),
                        mean_ms=float(np.mean([r["setup_ms"]+r["search_ms"] for r in rows])))
                    if m not in ("S12-A","S12-A5","S24-W"):
                        row.update(lower=sum(r["lower"] for r in rows),
                                   upper=sum(r["upper"] for r in rows))
                    if good:
                        row.update(edit_fraction=float(np.mean([r["edit"]/r["words"] for r in good])),
                                   changed=float(np.mean([r["changed"] for r in good])),
                                   median_read_ms=float(np.median([r["read_ms"] for r in good])))
                    result.append(row)
    return result


def compare(docs,methods=METHODS,key_fn=draw_key,payload_fn=payload,chooser=choices,
            bits=None,alphas=(.001,.01)):
    rows = []
    targets = defaultdict(dict)
    for doc in docs:
        t = time.process_time()
        for seed in SEEDS:
            for a in alphas:
                for m in methods:
                    for row,text in outcomes(doc,m,seed,a,key_fn,payload_fn,chooser,bits):
                        if m=="S24" and text and a==.001 and row["b"] in (8,0):
                            targets[doc["id"]].setdefault(row["b"],(row,text))
                        rows.append(row)
        print(doc["id"],doc["model"],sorted(targets[doc["id"]]),round(time.process_time()-t,3),
              flush=True)
    return rows,targets


def blind(docs,targets,folder):
    rng = np.random.default_rng(624221)
    packets = []
    index = []
    for j in rng.permutation(len(docs)):
        doc = docs[int(j)]
        links = targets[doc["id"]]
        b = 8 if 8 in links else 0
        if b not in links:
            continue
        record,result = links[b]
        original = int(np.random.default_rng([624221,doc["id"]]).integers(2))
        left,right = [doc["text"],result][::1-2*original]
        p = dict(id=len(packets),A=left,B=right)
        packets.append(p)
        index.append(dict(item=p["id"],id=doc["id"],b=b,seed=record["seed"],original=original))
    folder.mkdir(exist_ok=True,parents=True)
    dump(folder/"pairs.json",packets)
    dump(folder.parent/(folder.name+"-link.json"),index)


def run(folder):
    docs = material(HERE/"internal.jsonl")
    rows,targets = compare(docs)
    compact(HERE/"internal_results.jsonl",rows)
    summary = stats(rows)
    dump(HERE/"internal_report.json",summary)
    blind(docs,targets,folder)
    for r in summary:
        if r["model"]=="all" and r["alpha"]==.001:
            print(r["method"],r["b"],r["pass_count"],r.get("mean_ms"),r.get("lower"),
                  r.get("upper"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    run(**vars(p.parse_args()))
