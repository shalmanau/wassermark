"""Post hoc S53-E. Condition *only* on the preregistered public skip set."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from functools import lru_cache
import gc
import json
import math
from pathlib import Path
import resource
import time

import numpy as np

from research.word_pivots.batch import required
from research.word_pivots.controls import KEYS, HALF, inputs
from wassermark.lexical_pivot import Lexicon
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import cutoffs
from wassermark.wordcode import MIN_WORDS, words

from .corpus import apply_mask, fields, restore
from .variance import ALPHAS, gram_entries, histogram, kernel, sf


def thresholds(n,alpha):
    k = np.ones(int(n.max(initial=0))+1,dtype=np.int32)
    for m in np.unique(n):
        k[m] = required(int(m),alpha)
    return k


def projected(n,subset,alpha,pairs):
    """Variance explained by the subset, and total variance if other draws are row-local."""
    keep = np.diff(subset.indptr)
    k = thresholds(n,alpha)
    p = sf(np.arange(len(k)),k)
    diag = float((p[n]*(1.-p[n])).sum())
    shared,l,r,num = pairs
    # In the projection, two conditionally independent replicas of the same
    # document share exactly the 'keep' variables, not the entire document.
    marks,counts = np.unique(np.stack((keep,n)),axis=1,return_counts=True)
    total = diagonal = 0.
    cuts = np.r_[0,np.flatnonzero(shared[1:]!=shared[:-1])+1,len(shared)]
    ranges = {int(shared[lo]):slice(lo,hi) for lo,hi in zip(cuts,cuts[1:]) if hi>lo}
    for c in sorted(set(marks[0])|ranges.keys()):
        if c==0:
            continue
        sl = ranges.get(c,slice(0,0))
        selected = marks[0]==c
        a,b = np.r_[l[sl],marks[1,selected]],np.r_[r[sl],marks[1,selected]]
        active = np.union1d(a,b)
        table = kernel(int(c),active,k,p)
        cov = gram_entries(table,np.searchsorted(active,a),np.searchsorted(active,b))
        split = len(l[sl])
        total += float(2*num[sl]@cov[:split])
        diagonal += float(counts[selected]@cov[split:])
    if diagonal>diag+1.e-9 or total< -1.e-9:
        raise ArithmeticError("invalid restricted diagonal or covariance")
    return dict(projection=(total+diagonal)/len(n)**2,individual=(total+diag)/len(n)**2)


def split(n,subset):
    pairs = histogram(subset,lengths=n)
    return {a:projected(n,subset,a,pairs) for a in ALPHAS}


def fixed_scores(texts,head,fixed):
    lengths,used,points = [],[],[]
    for text in texts:
        terms = words(text)
        group = {(a,head(b)) for a,b in zip(terms,terms[1:])} if len(terms)>=MIN_WORDS else set()
        subset = sorted(k for k in group if k in fixed)
        lengths.append(len(group))
        used.append(len(subset))
        points.append(sum((fixed[k] for k in subset),start=np.zeros(3,np.int64)))
    return np.asarray(lengths),np.asarray(used),np.asarray(points)


def decompose(old,left,right):
    var = old["variance"]
    a,b = left["projection"],right["projection"]
    mixed = var-a-b
    if mixed< -1.e-14:
        raise ArithmeticError("negative interaction variance")
    return dict(variance=var,sd=math.sqrt(var),excluded_fraction=a/var,retained_fraction=b/var,
                mixed_fraction=mixed/var,explained_sd=math.sqrt(a),
                residual_sd=math.sqrt(var-a),independent_sd=math.sqrt(right["individual"]))


def run(folder,lang,source,tok,out):
    base = json.loads((Path(__file__).parent/(lang+".json")).read_bytes())
    lex = Lexicon(tok)
    head = lru_cache(maxsize=131072)(lambda x:lex.path(x)[0])
    skip = [tuple(x) for x in json.loads((folder/(lang+"_list.json")).read_bytes())]
    grid,public = cutoffs(3),fields(lang)
    fixed = {(a,h):np.array([bisect_right(grid,read((a,(h,)))) for read in public])
             for a,h in skip}
    quarter = HALF[lang]//2
    result = {}
    start = time.process_time()
    for name,texts in inputs(source,lang):
        matrix,hide,plain,masked,stats = restore(folder/f"{lang}_{name}.npz")
        removed = apply_mask(matrix,~hide)
        retained = apply_mask(matrix,hide)
        n,used,points = fixed_scores(texts[2*quarter:],head,fixed)
        if not (np.array_equal(n,np.diff(matrix.indptr)) and
                np.array_equal(used,np.diff(removed.indptr)) and
                np.array_equal(n-used,np.diff(retained.indptr))):
            raise ArithmeticError("different masks or group lengths")
        left = split(n,removed)
        right = split(n,retained)
        rows = {}
        for j,a in enumerate(ALPHAS):
            original = base["summary"][name]["H"]["laws"][j]
            if original["level"]!=a:
                raise ArithmeticError("different baseline level")
            row = decompose(original,left[a],right[a])
            k = thresholds(n,a)
            means = sf((n-used)[:,None],k[n,None]-points).sum(axis=0)
            row["base_hits"] = len(n)*original["mean"]
            row["cases"] = [{
                    "key":key,"predicted":float(means[i]),
                    "actual":int((plain[quarter:,i]<=a).sum()),
                    "filtered":int((masked[quarter:,i]<=a).sum())}
                    for i,key in enumerate(KEYS[lang])]
            rows[str(a)] = row
            print(lang,name,a,[round(row[f+"_fraction"],4) for f in ("excluded","retained","mixed")],
                  [(round(r["predicted"],1),r["actual"]) for r in row["cases"]],
                  round(time.process_time()-start,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  flush=True)
        result[name] = rows
        del matrix,removed,retained
        gc.collect()
    out.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("lang",choices=("ru","en"))
    cli.add_argument("source",type=Path)
    cli.add_argument("tok")
    cli.add_argument("out",type=Path)
    opt = cli.parse_args()
    run(opt.folder,opt.lang,opt.source,vocabulary(opt.tok),opt.out)
