"""Batched fixed-key conditional FPR checks with repeated intersections cached."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from research.conditional_pivot_s62.control import NAMES,RANDOM,controls,pvalues,projection_summary
from research.conditional_pivot_s62.data import restore
from research.conditional_pivot_s62.factor import base
from research.pivot_overlap.corpus import fields
from research.pivot_overlap.explain import thresholds
from research.pivot_overlap.variance import sf
from research.trace_s49.cpu import save
from research.word_pivots.controls import KEYS, HALF
from research.word_pivots.batch import ALPHAS
from wassermark.lexical_pivot import M
from .partition import load
from .radial import Radial,auxiliary,stretch,points


HERE=Path(__file__).parent


class Intersections:
    def __init__(self,x,profile):
        self.x=x
        groups={}
        ptr=[0]
        ids=[]
        for i in range(len(x.indptr)-1):
            branches=defaultdict(list)
            for e in x.indices[x.indptr[i]:x.indptr[i+1]]:
                branches[profile.which[e]].append(e)
            for row in branches.values():
                ids.append(groups.setdefault(tuple(row),len(groups)))
            ptr.append(len(ids))
        self.map=csr_matrix((np.ones(len(ids),np.int32),ids,ptr),shape=(x.shape[0],len(groups)))
        sections=defaultdict(list)
        for tag,i in groups.items():
            sections[len(tag)].append((i,*tag))
        self.parts=[np.array(rows,dtype=np.int32) for rows in sections.values()]

    def score(self,field):
        if not np.all(field.valid):
            raise ValueError("unscorable trial")
        old=self.x@base(field.raw)
        scored=np.empty((self.map.shape[1],field.size),dtype=np.int32)
        for section in self.parts:
            k=section.shape[1]-1
            count=max(1,524288//k//field.size)
            for j in range(0,len(section),count):
                slab=section[j:j+count]
                ids=slab[:,1:]
                leaf=field.profile.which[ids[:,0]]
                z=field.lo[ids]
                t=field.total[leaf]
                m=field.profile.size[leaf,None]
                scale=stretch(k,m,z.sum(axis=1)/t)/t
                scored[slab[:,0]]=points(z*scale[:,None,:]).sum(axis=1,dtype=np.int32)
        return old,self.map@scored


def measure(n,x,field):
    matrix=Intersections(x,field.profile)
    req=[thresholds(n,a)[n] for a in ALPHAS]
    sizes=n-np.diff(x.indptr)
    sums=[]
    for s in matrix.score(field):
        sums.append(np.stack([sf(sizes[:,None],r[:,None]-s).mean(axis=0) for r in req]))
    return projection_summary(*sums)


def run(folder,lang):
    start=time.process_time()
    profile=load(folder,lang)
    getters=fields(lang)
    raw=[[fn((w,(h,))) for fn in getters] for w,h in profile.labels]
    extra=np.column_stack([auxiliary(k,len(profile.size)) for k in KEYS[lang]])
    public=Radial(profile,raw,extra)
    random=np.random.default_rng(620417+(lang=="ru")).integers(0,M,(len(profile.labels),RANDOM),dtype=np.int64)
    new=Radial(profile,random,profile.extras(RANDOM,[620517,len(profile.labels)]))
    fourth=HALF[lang]//2
    frames={}
    moments={}
    ref=json.loads((HERE.parent/(lang+".json")).read_text())
    for name in NAMES[lang]:
        n,x,rare=restore(folder,lang,name,len(profile.labels))
        old,beta=Intersections(x,profile).score(public)
        frames[name]=dict(H=pvalues(n,old+rare),radial=pvalues(n,beta+rare),
                          mask=pvalues(n-np.diff(x.indptr),rare))
        for i in range(0,len(n),83):
            idx=x.indices[x.indptr[i]:x.indptr[i+1]]
            match,ok=public.score(idx)
            if not ok or not np.array_equal(match,beta[i]):
                raise ArithmeticError("incorrect vectorized score")
        print("public",name,round(time.process_time()-start,1),flush=True)
        moments[name]=measure(n[fourth:],x[fourth:],new)
        for a,p in moments[name].items():
            for kind in ("mean_H","sd_H"):
                if not np.isclose(p[kind],ref["projection"][name][a][kind],rtol=1.e-10,atol=0.):
                    raise ArithmeticError("S62 randomization changed")
        print(name,"sd reduction %",[round(100*v["reduction"],2) for v in moments[name].values()],
              "process s",round(time.process_time()-start,2),flush=True)
    levels,checks=controls(frames,lang,("H","mask","radial"))
    for method in ('H','mask'):
        if levels[method]!=ref["levels"][method]:
            raise ArithmeticError('mismatched baselines')
    def key(c):return tuple(c[k] for k in ("key","source","reader","mode","alpha"))
    reference={key(c):c["hits"] for c in ref["checks"] if c['reader']!='conditional'}
    if reference!={key(c):c["hits"] for c in checks if c['reader']!='radial'}:
        raise ArithmeticError('mismatched S62 public counts')
    path=folder/(lang+"_leaves.json")
    save(HERE/(lang+".json"),dict(projection=moments,checks=checks,levels=levels,
               frequent=len(profile.labels),sizes=(profile.size-1).tolist(),
               partition=hashlib.sha256(path.read_bytes()).hexdigest()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('lang',choices=NAMES)
    run(**vars(cli.parse_args()))
