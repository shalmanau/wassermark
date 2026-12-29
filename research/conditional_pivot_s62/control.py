"""Direct per-key tests and simulation of the contribution of the frequent-group table."""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy.stats import beta,binomtest

from research.pivot_overlap.control import rejection_level
from research.pivot_overlap.corpus import fields
from research.pivot_overlap.explain import thresholds
from research.pivot_overlap.variance import sf
from research.trace_s49.cpu import save
from research.word_pivots.controls import KEYS, HALF, calibrated
from research.word_pivots.batch import ALPHAS
from wassermark.lexical_pivot import M
from wassermark.word_tracks import tail
from .data import get_profile,restore
from .factor import H_MIN,Field,base,fisher,location

HERE=Path(__file__).parent
NAMES={"ru":("wiki","chat","human"),"en":("chat","human")}
RANDOM=512
RULES=("H","mask","conditional")


def score_many(table,x):
    """Known frequent groups only, feature matrix shape documents x common groups."""
    h=np.sqrt(np.maximum(0.,1.-x@table.w2))
    if np.min(h)<=H_MIN or not np.all(table.valid):
        raise ValueError("unscorable trial")
    out=x@base(table.raw)
    z=np.zeros_like(out)
    shift=location(x@table.wg,table.mu[None,:],h[:,None])
    for start in range(0,x.shape[0],96):
        end=min(start+96,x.shape[0])
        idx=x.indices[x.indptr[start]:x.indptr[end]]
        if not len(idx):
            continue
        ptr=x.indptr[start:end+1]-x.indptr[start]
        count=np.diff(ptr)
        active=count>0
        y=table.lo[idx]+table.profile.b[idx,None]*np.repeat(shift[start:end],count,axis=0)
        z[start:end][active]=np.add.reduceat(fisher(y),ptr[:-1][active],axis=0)
    return out,z


def frequent_projection(profile,x,n,targets,random):
    """E[alert rate | common table]. Shared rare groups affect variance, not this mean."""
    sums=[[],[]]
    sizes=n-np.diff(x.indptr)
    for start in range(0,random.shape[1],32):
        table=Field(profile,random[:,start:start+32])
        for method,s in enumerate(score_many(table,x)):
            value=np.stack([sf(sizes[:,None],req[:,None]-s).mean(axis=0) for req in targets])
            sums[method].append(value)
    old,new=(np.column_stack(group) for group in sums)
    return projection_summary(old,new)


def projection_summary(old,new):
    by={}
    rng=np.random.default_rng(620319)
    # Paired resampling across independent key tables, not across documents.
    r=rng.integers(0,old.shape[1],size=(4096,old.shape[1]))
    for j,a in enumerate(ALPHAS):
        x1,x2=old[j],new[j]
        change=1.-x2[r].std(axis=1)/x1[r].std(axis=1)
        by[str(a)]=dict(mean_H=float(x1.mean()),mean_new=float(x2.mean()),
                       sd_H=float(x1.std(ddof=1)),sd_new=float(x2.std(ddof=1)),
                       reduction=float(1.-x2.std()/x1.std()),
                       paired_interval=np.quantile(change,[.025,.975]).tolist(),pairs=x1.size)
    return by


def pvalues(size,score):
    return np.array([[tail(int(count),int(v)) for v in group] for count,group in zip(size,score,strict=True)])


def controls(frames,lang,rules=RULES):
    fourth=HALF[lang]//2
    checks=[]
    levels={}
    for rule in rules:
        levels[rule]={}
        for j,key in enumerate(KEYS[lang]):
            refs=[v[rule][:fourth,j] for v in frames.values()]
            cuts={str(a):rejection_level(refs,a) for a in ALPHAS}
            levels[rule][str(key)]=cuts
            for source,mat in frames.items():
                values=mat[rule][fourth:,j]
                adjusted=calibrated(values,refs)
                for alpha in ALPHAS:
                    if not np.array_equal(adjusted<=alpha,values<=cuts[str(alpha)]):
                        raise ArithmeticError("incorrect rank threshold")
                    for kind,p in [("raw",values),("calibrated",adjusted)]:
                        n=len(p)
                        hits=int((p<=alpha).sum())
                        pval=float(binomtest(hits,n,alpha,alternative="greater").pvalue)
                        high=1. if hits==n else float(beta.ppf(.95,hits+1,n-hits))
                        checks.append(dict(lang=lang,reader=rule,key=key,source=source,mode=kind,
                                           n=n,alpha=alpha,hits=hits,upper95=high,p_excess=pval,
                                           flag=pval<.05/90))
    return levels,checks


def run(folder,lang):
    start=time.process_time()
    path=folder/(lang+"_weights.json")
    b=get_profile(path)
    public=b.from_functions(fields(lang))
    random=np.random.default_rng(620417+(lang=="ru")).integers(0,M,(len(b.b),RANDOM),dtype=np.int64)
    fourth=HALF[lang]//2
    frames={}
    moments={}
    for name in NAMES[lang]:
        n,x,rare=restore(folder,lang,name,len(b.b))
        old,new=score_many(public,x)
        frames[name]=dict(H=pvalues(n,old+rare),conditional=pvalues(n,new+rare),
                          mask=pvalues(n-np.diff(x.indptr),rare))
        print("public",name,round(time.process_time()-start,1),flush=True)
        for i in range(0,len(n),83):
            idx=x.indices[x.indptr[i]:x.indptr[i+1]]
            match,ok=public.score(idx)
            if not ok or not np.array_equal(match,new[i]):
                raise ArithmeticError("incorrect vectorized score")
        req=[thresholds(n,a)[n[fourth:]] for a in ALPHAS]
        moments[name]=frequent_projection(b,x[fourth:],n[fourth:],req,random)
        print(name,"sd reduction %",[round(100*v["reduction"],2) for v in moments[name].values()],
              "process s",round(time.process_time()-start,2),flush=True)
    levels,checks=controls(frames,lang)
    ref=json.loads((HERE.parent/"pivot_overlap"/(lang+".json")).read_text())
    for method in ('H','mask'):
        if levels[method]!=ref["levels"][method]:
            raise ArithmeticError('mismatched baselines')
    def key(c):return tuple(c[k] for k in ("key","source","reader","mode","alpha"))
    reference={key(c):c["hits"] for c in ref["checks"]}
    if reference!={key(c):c["hits"] for c in checks if c['reader']!='conditional'}:
        raise ArithmeticError('mismatched S53 public counts')
    save(HERE/(lang+".json"),dict(projection=moments,checks=checks,levels=levels,
               frequent=len(b.b),weights=hashlib.sha256(path.read_bytes()).hexdigest()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('lang',choices=NAMES)
    run(**vars(cli.parse_args()))
