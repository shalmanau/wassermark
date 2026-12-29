"""Fit one direction on the first quarter only, extract sparse group memberships."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter,defaultdict
from functools import lru_cache
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from research.pivot_overlap.corpus import fields,groups
from research.word_pivots.controls import inputs,HALF
from wassermark.lexical_pivot import Lexicon
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import tail
from wassermark.wordcode import words, MIN_WORDS
from .factor import POINTS,Factor


def profile(folder,lang,head):
    fourth=HALF[lang]//2
    merged=set()
    # Sparse counters by source. No groups from either held-out split enter the fit.
    for name,documents in inputs(folder,lang):
        counts=Counter()
        for text in documents[:fourth]:
            counts.update(groups(text,head))
        merged.update(k for k,n in counts.items() if n*100>=fourth)
        del counts
    weights=defaultdict(float)
    for name,documents in inputs(folder,lang):
        for text in documents[:fourth]:
            visible=groups(text,head)
            if visible:
                inc=1./math.sqrt(len(visible))
                for label in visible&merged:
                    weights[label]+=inc
    return Factor(weights)


def get_profile(path):
    return Factor({(w,h):weight for w,h,weight in json.loads(path.read_bytes())})


def encode(folder,lang,tok,out):
    base=Path(__file__).parents[1]
    out.mkdir(exist_ok=True,parents=True)
    lex=Lexicon(vocabulary(tok))
    head=lru_cache(maxsize=256000)(lambda term:lex.path(term)[0])
    t=time.process_time()
    b=profile(folder,lang,head)
    dump=out/(lang+"_weights.json")
    dump.write_text(json.dumps([[w,h,u] for (w,h),u in zip(b.labels,b.b,strict=True)],ensure_ascii=False))
    b=get_profile(dump)
    fourth=HALF[lang]//2
    print(lang,len(b.b),round(float(b.b.max()),5),round(time.process_time()-t,2),flush=True)
    tables=fields(lang)
    points=POINTS.tolist()
    common=b.from_functions(tables)
    from .factor import base as points_for

    @lru_cache(maxsize=65536)
    def read(group):
        row=(group[0],(group[1],))
        return tuple(bisect_right(points,get(row)) for get in tables)

    with np.load(base/'word_pivots'/(lang+"_controls.npz")) as reference:
        for name,documents in inputs(folder,lang):
            source=documents[fourth:]
            ptr,idx=[0],[]
            private=[]
            sizes=[]
            for text in source:
                visible=groups(text,head) if len(words(text))>=MIN_WORDS else set()
                sizes.append(len(visible))
                row=[0]*3
                for e in visible:
                    if e in b.index:
                        idx.append(b.index[e])
                    else:
                        x=read(e)
                        for j in range(3):
                            row[j]+=x[j]
                private.append(row)
                ptr.append(len(idx))
            x=csr_matrix((np.ones(len(idx),np.int32),idx,ptr),shape=(len(source),len(b.b)))
            x.sort_indices()
            v=np.asarray(private,dtype=np.int32)
            n=np.asarray(sizes,dtype=np.int32)
            s=v+x@points_for(common.raw)
            check=np.array([[tail(int(count),int(val)) for val in a] for count,a in zip(n,s,strict=True)])
            if not np.array_equal(check,reference[name][fourth:,1,:]):
                raise ValueError("S50 control changed")
            np.savez_compressed(out/(lang+'_'+name+'.npz'),counts=n,rare=v,indices=x.indices,ptr=x.indptr)
            print(lang,name,len(n),x.nnz,round(time.process_time()-t,2),flush=True)
            del private,idx,x
            gc.collect()


def restore(folder,lang,name,width):
    with np.load(folder/(lang+'_'+name+'.npz')) as data:
        n,rare,indices,ptr=(data[k] for k in ('counts','rare','indices','ptr'))
    matrix=csr_matrix((np.ones(len(indices),np.int32),indices,ptr),shape=(len(n),width))
    if len(n)!=HALF[lang]*3//2 or np.any(np.diff(ptr)>n):
        raise ValueError('incompatible counts')
    return n,matrix,rare


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('lang',choices=('ru','en'))
    cli.add_argument('tok',type=Path)
    cli.add_argument('out',type=Path)
    encode(**vars(cli.parse_args()))
