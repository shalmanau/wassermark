"""Write in whole-sentence choices by constructing affine sub-alphabets."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable
import numpy as np
from wassermark.word_payload import BinaryBasis
from wassermark.wordcode import words


def affine(points):
    """Return one origin and an independent list of directions, or None."""
    origin=points[0]
    basis=BinaryBasis()
    directions=[]
    for j,z in enumerate(points[1:]):
        if basis.add(z^origin,j):
            directions.append(z^origin)
    if 1<<len(directions)!=len(points):
        return None
    return origin,tuple(directions)


def overlap(reference,text):
    v=set(words(text))
    return len(reference&v)/len(reference|v)


@dataclass(frozen=True)
class Patch:
    origin: int
    symbols: tuple[int,...]
    columns: tuple[int,...]


class Menu:
    """Precompute the largest affine choices and all pairs for one slot."""
    def __init__(self,r,i,options):
        self.options=options
        keys=list(options)
        if not keys or len(keys)>9:
            raise ValueError("one to nine distinct symbols required")
        def patch(a,ds):
            return Patch(a,ds,tuple(r.column(i,z) for z in ds))
        self.pairs=[patch(a,(a^b,)) for a,b in combinations(keys,2)]
        if len(keys)==1:
            self.pairs=[patch(keys[0],())]
        ref=set(words(options[keys[0]]))
        scores={z:overlap(ref,options[z]) for z in keys}
        for size in (8,4,2,1):
            if size>len(keys):
                continue
            best=[]
            for row in combinations(keys,size):
                result=affine(row)
                if result:
                    best.append((sum(scores[z] for z in row),patch(*result)))
            if best:
                self.best=[x[1] for x in sorted(best,key=lambda t:-t[0])]
                return
        raise ArithmeticError("no patch")


def solve(r,patches,pending):
    start=r.observation(x.origin for x in patches)
    by_width={}
    for b,v in pending:
        center,w=r.center(v,b)
        by_width.setdefault(w,[]).append((b,v,center))
    for w,queries in by_width.items():
        limit=(1<<w)-1
        matrix=BinaryBasis()
        variables=[]
        for i,p in enumerate(patches):
            for col,s in zip(p.columns,p.symbols,strict=True):
                matrix.add(col&limit,len(variables))
                variables.append((i,s))
        for b,v,center in queries:
            extra,mask=matrix.reduce((center^start)&limit)
            if extra:
                continue
            z=[p.origin for p in patches]
            while mask:
                j=mask.bit_length()-1
                mask^=1<<j
                index,delta=variables[j]
                z[index]^=delta
            yield (b,v),z


def encode(r,options,cases:Iterable[tuple[int,int|None]],seed,index,*,algorithm="affine",limit=1024):
    if not r.supports(len(options)):
        return {}
    if algorithm not in ("pair","random","affine"):
        raise ValueError("unknown choice rule")
    menus=[Menu(r,i,opts) for i,opts in enumerate(options)]
    rng=np.random.default_rng([62991,seed,index])
    pending=dict.fromkeys(cases)
    done={}
    if algorithm=="pair":
        limit=1
    for attempt in range(limit):
        if not pending:
            break
        if attempt==0:
            patches=[(m.best if algorithm=="affine" else m.pairs)[0] for m in menus]
        else:
            large=algorithm=="affine" and attempt%4!=0
            lists=[m.best if large else m.pairs for m in menus]
            patches=[ls[min(len(ls)-1,int(u*len(ls)))] for ls,u in zip(lists,rng.random(len(menus)),strict=True)]
        for label,symbols in solve(r,patches,list(pending)):
            text=[opts[s] for s,opts in zip(symbols,options,strict=True)]
            x=r.decode(" ".join(text))
            if not x.detected or (x.bits,x.value)!=label or x.distance!=0:
                raise ArithmeticError("failed self-check of selected sentences")
            done[label]=(attempt+1,text)
            del pending[label]
    return done
