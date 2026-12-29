"""Construct disjoint public list and calibration subsets. No text written to Git."""
from __future__ import annotations

import argparse
from array import array
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
import gc
import json
from pathlib import Path
import resource
import time

import numpy as np
from scipy.sparse import csr_matrix

from research.word_pivots.controls import KEYS, HALF, inputs
from wassermark.lexical_pivot import Lexicon, sample_key
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import cutoffs, tail
from wassermark.wordcode import MIN_WORDS, words


def groups(text, head):
    terms = words(text)
    return {(a,head(b)) for a,b in zip(terms,terms[1:])}


def excluded(folder,lang,head):
    fourth = HALF[lang]//2
    merged, stats = set(),{}
    for name,documents in inputs(folder,lang):
        counts = Counter()
        for text in documents[:fourth]:
            counts.update(groups(text,head))
        skip = {item for item,n in counts.items() if 100*n>=fourth}
        stats[name] = dict(total=len(counts), skipped=len(skip), peak=max(counts.values()))
        merged.update(skip)
        del counts
    return merged,stats


def fields(lang):
    return [sample_key(np.random.default_rng([8,k]).bytes(32)) for k in KEYS[lang]]


def graph(documents,head,skip,public):
    ptr = [0]
    indices,points = array("i"),array("H")
    words_seen, lookup = {},{}
    removed = array("b")
    grid = cutoffs(3)
    for text in documents:
        terms = words(text)
        if len(terms)>=MIN_WORDS:
            edges = {(a,head(b)) for a,b in zip(terms,terms[1:])}
            for prev,h in sorted(edges):
                p = words_seen.setdefault(prev,len(words_seen))
                if h>=1<<18:
                    raise ValueError("unexpected token")
                key = (p<<18)+h
                column = lookup.setdefault(key,len(lookup))
                if column==len(removed):
                    removed.append((prev,h) in skip)
                    x = prev,(h,)
                    points.extend(bisect_right(grid,read(x)) for read in public)
                indices.append(column)
        ptr.append(len(indices))
    points = np.asarray(points,dtype=np.int32).reshape(-1,len(public))
    removed = np.asarray(removed,bool)
    indices = np.asarray(indices,dtype=np.int32)
    matrix = csr_matrix((np.ones(len(indices),np.int32),indices,np.asarray(ptr,dtype=np.int32)),
                        shape=(len(documents),len(removed)))
    return matrix,points,removed


def groups_total(matrix, points):
    n = np.diff(matrix.indptr)
    total = matrix@points
    return np.array([[tail(int(count),int(s)) for s in row]
                     for count,row in zip(n,total,strict=True)])


def apply_mask(matrix, removed):
    m = matrix.copy()
    m.data[removed[m.indices]] = 0
    m.eliminate_zeros()
    return m


def save(folder,lang,tok,out):
    base = Path(__file__).parents[1]/"word_pivots"
    out.mkdir(exist_ok=True,parents=True)
    lex = Lexicon(tok)
    head = lru_cache(maxsize=131072)(lambda x:lex.path(x)[0])
    start = time.process_time()
    skip,stats = excluded(folder,lang,head)
    (out/f"{lang}_list.json").write_text(json.dumps(sorted(skip),ensure_ascii=False))
    print(lang,stats,"unique",len(skip),round(time.process_time()-start,1),flush=True)
    public = fields(lang)
    fourth = HALF[lang]//2
    with np.load(base/f"{lang}_controls.npz") as reference:
        for name,documents in inputs(folder,lang):
            source = documents[fourth:]
            matrix,points,removed = graph(source,head,skip,public)
            gc.collect()
            print(lang,name,matrix.shape,matrix.nnz,"built",round(time.process_time()-start,1),
                  resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
            plain = groups_total(matrix,points)
            if not np.array_equal(plain,reference[name][fourth:,1,:]):
                raise ValueError("different S50-H and S53 public scores")
            masked = groups_total(apply_mask(matrix,removed),points)
            test = matrix[fourth:]
            np.savez_compressed(out/f"{lang}_{name}.npz",indptr=test.indptr,
                                indices=test.indices,removed=removed,plain=plain,masked=masked,
                                metadata=json.dumps(dict(source=stats[name],all_excluded=len(skip))))
            print(lang,name,"done",round(time.process_time()-start,1),flush=True)
            del matrix,points,removed,test,plain,masked
            gc.collect()


def restore(path):
    with np.load(path,allow_pickle=False) as data:
        i,j,hide = data["indices"],data["indptr"],data["removed"]
        matrix = csr_matrix((np.ones(len(i),np.int32),i,j),shape=(len(j)-1,len(hide)))
        return matrix,hide,data["plain"],data["masked"],json.loads(str(data["metadata"]))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("lang",choices=("ru","en"))
    cli.add_argument("tok")
    cli.add_argument("out",type=Path)
    opt = cli.parse_args()
    save(opt.folder,opt.lang,vocabulary(opt.tok),opt.out)
