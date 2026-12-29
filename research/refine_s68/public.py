"""Measure published detector keys on whole reference sets and transfer controls."""
from __future__ import annotations

import argparse
import gc
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import resource
import time

import numpy as np
from scipy.sparse import csr_matrix

from research.pivot_overlap.control import rejection_level
from research.transfer_s66.corpus import datasets
from research.transfer_s66.run import candidates, FRESH as REFERENCE, secret
from research.word_pivots.controls import KEYS, HALF, inputs
from research.word_pivots.batch import ALPHAS, thresholds
from wassermark.lexical_pivot import Lexicon, level, sample_key
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words
from .edits import RULE_NAMES, feature, render
from .graphs import HERE, CONTEXT, Occurrences, frequent, save
from .library import Packed

FRESH = tuple(range(680401,680529))


def emit(labels, terms):
    for code in labels.tolist():
        p = code % CONTEXT
        group = code >> 21
        a, h = terms[group >> 18], group & ((1<<18)-1)
        yield ((terms[p] + " " + a) if p else a, h)


def design(n, labels, doc, columns):
    matrix = csr_matrix((np.ones(len(doc),np.int32), (doc,columns)), shape=(n,len(labels)))
    matrix.data.fill(1)
    if not matrix.has_canonical_format:
        raise ValueError("unexpected incidence")
    return matrix


class Block:
    """One view of cold or frequent groups for a complete fixed panel."""

    def __init__(self, x, hot, extend):
        subset = x.hot if hot else ~x.hot
        raw = x.group[subset]
        if extend:
            raw |= x.left[subset]
        labels, indices = np.unique(raw,return_inverse=True)
        self.x = design(x.n, labels, x.row[subset], indices.ravel())
        self.n = np.diff(self.x.indptr)
        self.packed = Packed(emit(labels,x.terms))
        self.combined = hot and extend
        if not self.combined:
            return
        first = x.first[x.hot[x.first]]
        initial = x.split[first]
        self.first = design(x.n, labels, x.row[first], np.searchsorted(labels,initial))
        self.base = np.diff(self.first.indptr)
        # Multiple contexts of one coarse group require joint max^d scoring.
        row = np.repeat(np.arange(x.n,dtype=np.int32),self.n)
        ident = (labels[self.x.indices] >> 21)*x.n + row
        _, inverse, count = np.unique(ident,return_inverse=True,return_counts=True)
        if int(count.sum()) != self.x.nnz or len(count) != self.first.nnz:
            raise ArithmeticError("unexpected multiplicity")
        self.multi = {}
        for d in np.unique(count[count>1]):
            match = np.where(count[inverse.ravel()] == d)[0]
            idx = match[np.argsort(ident[match])].reshape(-1,int(d))
            if np.any(ident[idx] != ident[idx[:,0],None]):
                raise ArithmeticError("inconsistent subgroup")
            self.multi[int(d)] = row[idx[:,0]], self.x.indices[idx]

    def read(self, keys, native):
        values = self.packed.evaluate(keys,native=native)
        points = np.searchsorted(thresholds(1,1), values, side="right").astype(np.int32)
        total = self.x @ points
        if not self.combined:
            return self.n,total
        top = total.copy()
        for d,(rows, members) in self.multi.items():
            raw = values[members].max(axis=1)
            change = np.searchsorted(thresholds(d,1), raw, side="right") - points[members].sum(1)
            np.add.at(top,rows,change)
        return (self.n,total), (self.base,self.first @ points), (self.base,top)


class Panel:
    def __init__(self, docs, head, common):
        t = Occurrences(docs,head,common)
        self.cold = Block(t,False,False)
        self.wide = Block(t,False,True)
        self.hot = Block(t,True,False)
        self.expand = Block(t,True,True)
        self.n = t.n
        self.common = common
        self.checks = {i:[(w,head(w)) for w in words(docs[i])]
                       for i in {0,self.n//2,self.n-1}}
        self.distinct = sum(len(v.packed.starts)-1 for v in (self.cold,self.wide,self.hot,self.expand))

    def scores(self, seeds, native, verify):
        keys = [secret(k) for k in seeds]
        cn, cold = self.cold.read(keys,native)
        tn, wide = self.wide.read(keys,native)
        hn, hot = self.hot.read(keys,native)
        (sn, split), (fn, first), (mn, top) = self.expand.read(keys,native)
        if not np.array_equal(hn,fn) or not np.array_equal(hn,mn):
            raise ArithmeticError("changed base length")
        values = {
            "H":(cn+hn,cold+hot), "mask":(cn,cold),
            "split":(cn+sn,cold+split), "triple":(tn+sn,wide+split),
            "first":(cn+fn,cold+first), "max":(cn+mn,cold+top),
        }
        if verify:
            for j,key in enumerate(keys):
                number = sample_key(key)
                for i,seq in self.checks.items():
                    for method,(n,s) in values.items():
                        cells,_,_ = render(seq,method,self.common)
                        exact = sum(level(max(number(feature(a,h,p)) for p in choices),
                                          len(choices),1) for a,h,choices in cells)
                        if exact != int(s[i,j]) or int(n[i]) != len(cells):
                            raise ArithmeticError(f"batch differs from scalar reader for {method}")
        return values


def sources(archive, controls, lang, public):
    meta = json.loads((HERE.parent/"transfer_s66"/(lang+".json")).read_bytes())
    for name, docs, info in datasets(archive,controls,lang):
        before = meta["meta"]["corpus"]["parts"][name]
        if any(value != before[key] for key,value in info.items()):
            raise ValueError("different S66 source")
        yield name, docs
    if public:
        for name, docs in inputs(controls,lang):
            yield name,docs[HALF[lang]:]


def levels(runs, key, rule):
    return {str(a):min(data[str(key)][rule][str(a)]
                          for name,data in runs.items() if name.startswith("fit_")) for a in ALPHAS}


def measure(rows, batch, fit, runs):
    summary = {str(seed):{} for seed in batch}
    for mode,(sizes,scores) in rows.items():
        p = candidates(sizes,scores)
        for j,key in enumerate(batch):
            values = p[:,j]
            if fit:
                out = {str(a):rejection_level([values],a) for a in ALPHAS}
            else:
                boundary = levels(runs,key,mode)
                out = {str(a):dict(raw=int((values<=a).sum()),
                                   adjusted=int((values<=boundary[str(a)]).sum())) for a in ALPHAS}
            summary[str(key)][mode] = out
    return summary


def validate(data, lang, keys):
    rows = data["scores"]
    ref = json.loads((HERE.parent/"transfer_s66"/(lang+".json")).read_bytes())["runs"]
    previous = json.loads((HERE.parent/"pivot_overlap"/(lang+".json")).read_bytes())
    for k in map(str,keys):
        if k not in ref:
            continue
        for rule in ("H","mask"):
            expected = ref[k][rule]
            if levels(rows,k,rule) != expected["levels"]:
                raise ValueError(f"{lang} {rule} {k} different reference cutoffs")
            for name, row in expected["trials"].items():
                if rows[name][k][rule] != row:
                    raise ValueError(f"S66 {name} {k} {rule} mismatch")
    for item in previous["checks"]:
        if item["key"] not in keys:
            continue
        mode = "adjusted" if item["mode"] == "calibrated" else "raw"
        path = rows[item["source"]][str(item["key"])][item["reader"]]
        if path[str(item["alpha"])][mode] != item["hits"]:
            raise ValueError(f"different S53 baseline {item}")
    for source, table in rows.items():
        if set(table) != set(map(str,keys)):
            raise ValueError(f"incomplete {source} table")
        for key in table:
            if set(table[key]) != set(RULE_NAMES):
                raise ValueError("missing rule")


def run(archive,controls,lists,lang,tokenizer,out,*,native=False,batch=8,panel="public"):
    keys = list({"public":KEYS[lang],"confirm":(*REFERENCE,*FRESH),"reference":REFERENCE,
                 "fresh":FRESH}[panel])
    if not 1<=batch<=16:
        raise ValueError("invalid batch")
    lex = Lexicon(vocabulary(tokenizer))
    head = lru_cache(maxsize=131072)(lambda term: lex.path(term)[0])
    common = frequent(lists,lang)
    hashes = {f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
              for f in ("public.py","edits.py","graphs.py","library.c","library.py")}
    meta = dict(lang=lang,panel=panel,keys=keys,hashes=hashes,native=native)
    data = json.loads(out.read_bytes()) if out.exists() else dict(meta=meta,scores={},cost={})
    if data["meta"] != meta:
        raise ValueError("incompatible partial results")
    runs, cost = data["scores"], data["cost"]
    for name, docs in sources(archive,controls,lang,panel=="public"):
        rows = runs.setdefault(name,{})
        if len(rows) == len(keys):
            continue
        start = time.process_time()
        corpus = Panel(docs,head,common)
        spent = time.process_time()-start
        info = cost.setdefault(name,dict(prepare=0.,score=0.,distinct=corpus.distinct,n=corpus.n))
        info["prepare"] += spent
        for offset in range(0,len(keys),batch):
            subset = [k for k in keys[offset:offset+batch] if str(k) not in rows]
            if not subset:
                continue
            start = time.process_time()
            vals = corpus.scores(subset,native,offset==0 or offset+batch>=len(keys))
            rows.update(measure(vals,subset,name.startswith("fit_"),runs))
            info["score"] += time.process_time()-start
            info["peak_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            print(name,len(rows),info["n"],corpus.distinct,round(spent,1),
                  round(info["score"],1),info["peak_kb"],flush=True)
            del vals
            save(out,data)
        del corpus
        gc.collect()
    validate(data,lang,keys)
    print("verified",lang,panel,len(keys),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("controls",type=Path)
    cli.add_argument("lists",type=Path)
    cli.add_argument("lang",choices=("ru","en"))
    cli.add_argument("tokenizer",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--native",action="store_true")
    cli.add_argument("--batch",type=int,default=8)
    cli.add_argument("--panel",choices=("public","reference","fresh","confirm"),default="public")
    run(**vars(cli.parse_args()))
