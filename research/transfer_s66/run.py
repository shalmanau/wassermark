"""Full-key, matched transfer trials. Persist counts only, resume by fingerprint."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import hashlib
from itertools import islice
import json
from pathlib import Path
import time

import numpy as np
from research.conditional_pivot_s62.beta.batch import Intersections
from research.conditional_pivot_s62.beta.radial import Radial,auxiliary
from research.conditional_pivot_s62.factor import Conditional,POINTS
from research.pivot_overlap.control import rejection_level
from research.trace_s49.cpu import save
from research.word_pivots.controls import KEYS
from research.word_pivots.batch import ALPHAS,required
from wassermark.lexical_pivot import Lexicon,Reader,sample_key
from wassermark.word_tracks import tail
from wassermark.prose_generate import vocabulary
from .corpus import HERE, N, compile_data

RULES=("H","mask","radial")
FRESH=tuple(range(660401,660529))


def secret(seed):
    return np.random.default_rng([8,seed]).bytes(32)


def candidates(n,s):
    """Truncate unneeded exact tails above .01 without changing capped cutoffs."""
    lower=np.array([required(int(k),ALPHAS[0]) for k in n],dtype=np.int32)
    result=np.ones(s.shape,dtype=float)
    for i,j in zip(*np.where(s>=lower[:,None]),strict=True):
        result[i,j]=tail(int(n[i]),int(s[i,j]))
    return result


def estimate(parts,values):
    refs=[v for name,subset in parts.items() if name.startswith("fit_") for v in [values[subset]]]
    cuts={str(a):rejection_level(refs,a) for a in ALPHAS}
    trials={}
    for name,subset in parts.items():
        if name.startswith("fit_"):
            continue
        p=values[subset]
        trials[name]={str(a):dict(raw=int((p<=a).sum()),adjusted=int((p<=cuts[str(a)]).sum())) for a in ALPHAS}
    return dict(levels=cuts,trials=trials)


def grouped(corpus,view,keys,lex,verify):
    fns=[sample_key(secret(k)) for k in keys]
    profile=corpus.profile
    common=len(profile.labels)
    raw=[[fn((w,(h,))) for fn in fns] for w,h in profile.labels]
    extra=np.column_stack([auxiliary(k,len(profile.size)) for k in keys])
    field=Radial(profile,raw,extra)
    ordinary,radial=view.score(field)
    points=POINTS.tolist()
    count=len(corpus.index)-common
    rare=np.empty((count,len(keys)),dtype=np.int16)
    for j,fn in enumerate(fns):
        iterator=(bisect_right(points,fn((w,(h,)))) for w,h in islice(corpus.index,common,None))
        rare[:,j]=np.fromiter(iterator,dtype=np.int16,count=count)
    private=corpus.rare@rare.astype(np.int32)
    n=corpus.n
    rows=dict(H=(n,ordinary+private),mask=(np.diff(corpus.rare.indptr),private),radial=(n,radial+private))
    if verify:
        public=[Reader(lex,secret(key),mode="H") for key in keys]
        direct=Conditional(field,lambda e:np.array([fn(e) for fn in fns]))
        for i,text in corpus.examples:
            terms,edges=lex.edges(text)
            k,beta=direct.detect([e.group for e in edges])
            if k!=n[i] or len(terms)<8 or not np.array_equal(beta,rows['radial'][1][i]):
                raise ArithmeticError("radial mismatch")
            kept=set(e.group for e in edges)-set(profile.index)
            for j,reader in enumerate(public):
                if reader.detect(text)!=tail(k,int(rows["H"][1][i,j])):
                    raise ArithmeticError("H mismatch")
                expected=sum(bisect_right(points,fns[j]((w,(h,)))) for w,h in kept)
                if expected!=private[i,j] or len(kept)!=rows["mask"][0][i]:
                    raise ArithmeticError("mask mismatch")
    out={str(k):{} for k in keys}
    for how,(n,scores) in rows.items():
        p=candidates(n,scores)
        for j,key in enumerate(keys):
            out[str(key)][how]=estimate(corpus.parts,p[:,j])
    return out


def run(lang,folder,controls,profiles,tok,small=False):
    begin=time.process_time()
    vocab=vocabulary(tok)
    lex=Lexicon(vocab)
    c=compile_data(lang,folder,controls,profiles,vocab,24 if small else N)
    view=Intersections(c.frequent,c.profile)
    public=list(KEYS[lang])
    keys=public+(list(FRESH) if not small else [FRESH[0]])
    print(lang,"n",len(c.n),"pairs",len(c.index),"time",round(time.process_time()-begin,1),flush=True)
    ref=json.loads((HERE.parent/"conditional_pivot_s62"/"beta"/(lang+".json")).read_bytes())
    version={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),HERE/'corpus.py')}
    record=dict(lang=lang,corpus=c.meta,keys=keys,hashes=version)
    dest=folder/(lang+("-smoke" if small else "-output")+".json")
    if dest.exists():
        previous=json.loads(dest.read_bytes())
        if previous["meta"]!=record:
            raise ValueError("incompatible results")
        rows=previous["runs"]
    else:
        rows={}
    batches=[public]+[keys[i:i+4] for i in range(len(public),len(keys),4)]
    for j,batch in enumerate(batches):
        missing=[k for k in batch if str(k) not in rows]
        if not missing:
            continue
        scored=grouped(c,view,missing,lex,verify=small or j in (0,1,len(batches)-1))
        if not small and j==0:
            for k,methods in scored.items():
                for m,v in methods.items():
                    if v["levels"]!=ref["levels"][m][k]:
                        raise ValueError(f"S62-B calibration drift {k} {m}")
        rows.update(scored)
        save(dest,dict(meta=record,runs=rows))
        print(lang,len(rows),round(time.process_time()-begin,2),'seconds CPU',flush=True)
    if set(rows)!=set(map(str,keys)):
        raise ValueError("incomplete key set")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("lang",choices=("ru","en"))
    for name in ("folder","controls","profiles","tok"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--small",action="store_true")
    run(**vars(cli.parse_args()))
