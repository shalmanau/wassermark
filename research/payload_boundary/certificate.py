"""Conservative S38-C tests with hypothetical unknown scores. No replacement search."""
from __future__ import annotations

import argparse

import json
from pathlib import Path
import math
import time

import numpy as np
from scipy.special import gammaincc

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.collect import load
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, layout, secret
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import select
from wassermark.walsh_clock import WEIGHTS, scores, tail
from wassermark.walsh_local import cell
from wassermark.wordcode import words

UP = int(WEIGHTS[-1])
STAGES = ("level","same","other","presence")


def materials(reader, pairs, b):
    hist = {cell(a,i):1 for a,i in pairs}
    if not hist:
        return np.zeros(1<<b,dtype=np.int64)
    return scores(*reader.encoders[b].tables(hist),b)


def fixed_bounds(reader, b, m, h, pairs, marker_min=1.):
    """Prefix and unaffected suffix fixed. Remaining address scores bounded independently."""
    n = len(pairs)
    if n > h:
        raise ValueError("too many known events")
    other = 24-b
    own = materials(reader,pairs,b)
    alt = materials(reader,pairs,other)
    lower = int(own[m])
    own[m] = -1
    upper = int(own.max())+(h-n)*UP
    cross = int(alt.max())+(h-n)*UP
    p = min(1.,(1<<b)*tail(h,lower))
    enemy = min(1.,(1<<other)*tail(h,cross))
    valid = dict(level=1.,same=lower>upper,other=p<enemy,presence=p<marker_min)
    verdict = {}
    for alpha in ALPHAS:
        current = True
        rights = {}
        for stage in STAGES:
            current &= 3*p<=alpha if stage=="level" else bool(valid[stage])
            rights[stage] = current
        verdict[str(alpha)] = rights
    return dict(h=h,fixed=n,margin=lower-upper,p=p,competing=enemy,marker=marker_min,
                stages=verdict)


def fresh(tok, original, first):
    # Existence witness only. Its contributions at and next to the edit are
    # completely unknown to the bound. The numerical criterion uses no choice
    # between candidate replacements.
    occupied = {i for _,i in original.events}
    for w in ("дом","лес","мир","год","он","она","его","вода","время","город","путь","их",
              "мы","вы","вид","день","труд","дело","ночь","где","тут","или","так","есть",
              "человек","страна","поле","речь","идёт","парк","пять","город","земля","это",
              "цвет","кот","нет","я","да","свет","море","звук","был","под","над","кто"):
        s = words(w)[0]
        ids = tok.encode(("" if first else " ")+s,add_special_tokens=False).ids
        if len(ids)==1 and ids[0] not in occupied:
            return s
    raise ValueError("no one-token existence witness in the fixed set")


def inspect(source,reader):
    tok = reader.local.tok
    b,m = source.bits,source.value
    x = layout(tok,source.text)
    h = x.wc-1
    base = reader.candidates(source.text)
    out = dict(group=source.channel,question=source.question,bits=b,
               origin={str(a):bool(z.detected and z.bits==b and z.value==m)
                       for a in ALPHAS for z in [select(base,alpha=a)]})
    if not any(out["origin"].values()):
        return out
    # No leading space can occur inside the first word. Only those later
    # contexts whose previous ID begins with space are retained.
    pairs = [e for flag,e in zip(x.head,x.events,strict=True) if flag and
             tok.id_to_token(e[0][0]).startswith("\u0120")]
    out["free_first"] = fixed_bounds(reader,b,m,h,pairs)
    terms = words(source.text)
    novel = {t:fresh(tok,x,t) for t in (True,False)}
    results = []
    for k in range(x.wc):
        text = " ".join(terms[:k]+[novel[k==0]]+terms[k+1:])
        y = layout(tok,text)
        slot = y.head.cumsum()
        local = (slot==k) | (y.head & (slot==k+1))
        if (int((slot==k).sum())!=1 or int(local.sum())!=1+int(k<x.wc-1) or
                y.wc!=x.wc or local.shape!=y.head.shape):
            raise ValueError("first-token boundary shifted")
        # Only one unknown event for the final slot, otherwise exactly two.
        fixed = [e for flag,e in zip(y.head&~local,y.events,strict=True) if flag]
        marker_upper = math.fsum(53*math.log(2) if flag else
                                  -math.log1p(-reader.local.uniform(a,i))
                                  for flag,(a,i) in zip(local,y.events,strict=True))
        results.append(fixed_bounds(reader,b,m,h,fixed,float(gammaincc(y.n,marker_upper))))
    out["single"] = dict(n=x.wc,
        worst_margin=min(r["margin"] for r in results),
        kept={str(a):{stage:sum(z["stages"][str(a)][stage] for z in results)
                      for stage in STAGES} for a in ALPHAS})
    return out


def summarize(rows):
    results = {}
    for a in map(str,ALPHAS):
        active = [r for r in rows if r["origin"][a]]
        initial = [r["free_first"] for r in active]
        free = {s:sum(z["stages"][a][s] for z in initial) for s in STAGES[:2]}
        single = [r["single"] for r in active]
        profile = dict(accepted=len(active),first=free,
            all={s:sum(z["kept"][a][s]==z["n"] for z in single) for s in STAGES},
            positions=sum(z["n"] for z in single),
            passed={s:sum(z["kept"][a][s] for z in single) for s in STAGES})
        results[a] = profile
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("vocab","results","ballots","out"):
        parser.add_argument(k,type=Path)
    opt = parser.parse_args()
    tok = vocabulary(opt.vocab)
    records = []
    start = time.perf_counter()
    for r in load(opt.results,opt.ballots):
        if r.russian and r.bits:
            records.append(inspect(r,BoundaryPayload(tok,secret(r.key))))
            print(len(records), round(time.perf_counter()-start,2),flush=True)
    if len(records)!=36:
        raise ValueError("missing records")
    counts = summarize(records)
    opt.out.write_text(json.dumps(dict(summary=counts,details=records),indent=2)+"\n")
    print("S38-C",counts)


if __name__=="__main__":
    main()
