"""S62-B data partition. Fit source-specific coordinates without any secret."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from research.conditional_pivot_s62.data import get_profile
from research.pivot_overlap.corpus import groups
from research.word_pivots.controls import inputs, HALF
from wassermark.lexical_pivot import Lexicon
from wassermark.prose_generate import vocabulary


def partition(values,limit=32):
    v=np.asarray(values,dtype=float)
    if (v.ndim!=2 or not v.size or limit<1 or not np.isfinite(v).all() or
            np.any(v<0) or not np.all(np.max(v,axis=1)>0)):
        raise ValueError('bad source coordinates')
    leaves=[]

    def split(ids):
        if len(ids)<=limit:
            leaves.append(sorted(ids))
            return
        j=int(np.argmax(v[ids].var(axis=0)))
        ordered=sorted(ids,key=lambda i:(v[i,j],i))
        cut=len(ordered)//2
        split(ordered[:cut])
        split(ordered[cut:])

    split(list(range(len(v))))
    return leaves


class Partition:
    def __init__(self,profile,leaves):
        self.labels=profile.labels
        self.index=profile.index
        self.leaves=tuple(np.array(g,dtype=np.int32) for g in leaves)
        n=len(profile.labels)
        if (not self.leaves or any(len(g)<1 or len(g)>32 for g in self.leaves) or
                not np.array_equal(np.sort(np.concatenate(self.leaves)),np.arange(n))):
            raise ValueError('invalid partition')
        self.size=np.array([len(g)+1 for g in self.leaves],dtype=np.int32)
        self.which=np.empty(n,np.int32)
        for i,g in enumerate(self.leaves):
            self.which[g]=i

    def extras(self,repeats,seed):
        # Independent auxiliary namespace, never used in sampling the text.
        from wassermark.lexical_pivot import M
        return np.random.default_rng(seed).integers(0,M,(len(self.size),repeats),dtype=np.int64)


def fit(folder,lang,tok,out):
    base=get_profile(out/(lang+"_weights.json"))
    lex=Lexicon(vocabulary(tok))
    head=lru_cache(maxsize=256000)(lambda term:lex.path(term)[0])
    fourth=HALF[lang]//2
    coord={}
    for name,documents in inputs(folder,lang):
        col=np.zeros(len(base.b))
        for text in documents[:fourth]:
            visible=groups(text,head)
            if visible:
                inc=1./math.sqrt(len(visible))
                for label in visible:
                    if label in base.index:
                        col[base.index[label]]+=inc
        coord[name]=col
    names=sorted(coord)
    values=np.column_stack([coord[k] for k in names])
    whole=values.sum(axis=1)
    if not np.allclose(whole/np.linalg.norm(whole),base.b,rtol=1.e-12,atol=0.):
        raise ValueError("S62 coordinates changed")
    leaves=partition(values)
    b=Partition(base,leaves)
    report=dict(sources=names,values=values.tolist(),leaves=leaves)
    (out/(lang+"_leaves.json")).write_text(json.dumps(report,sort_keys=True,allow_nan=False))
    print(lang,names,len(whole),len(leaves),min(b.size)-1,max(b.size)-1)


def load(folder,lang):
    base=get_profile(folder/(lang+"_weights.json"))
    data=json.loads((folder/(lang+"_leaves.json")).read_bytes())
    if data["leaves"]!=partition(data["values"]):
        raise ValueError("partition changed")
    return Partition(base,data["leaves"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('lang',choices=('ru','en'))
    cli.add_argument('tok',type=Path)
    cli.add_argument('out',type=Path)
    fit(**vars(cli.parse_args()))
