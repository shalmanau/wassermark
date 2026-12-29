"""S38-C2. Certify substitutions with a single canonical ID in the new slot."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import math
import re
import time

import numpy as np
from scipy.special import gammaincc

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.certificate import fixed_bounds, fresh
from research.payload_boundary.collect import load
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, layout, secret
from wassermark.local_race import VOCAB
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import select
from wassermark.wordcode import words


def dictionary(tok, language):
    pattern = re.compile(" ?[а-я]+" if language=="ru" else " ?[a-z]+")
    result = {True:{},False:{}}
    for t in range(VOCAB):
        raw = tok.decode([t])
        if pattern.fullmatch(raw) and tok.encode(raw,add_special_tokens=False).ids==[t]:
            result[not raw.startswith(" ")][t] = raw.strip()
    return result


def success(panel,src,alpha):
    z = select(panel,alpha=alpha)
    return z.detected and z.bits==src.bits and z.value==src.value


def marker(reader,y,start,choices):
    """Exact marker competition outside the unchanged suffix. The prefix is not reset."""
    events = y.events
    addr = events[start][0]
    prefix = Counter(t for _,t in events[:start])
    fixed = [-math.log1p(-reader.local.uniform(a,i)) for j,(a,i) in enumerate(events)
             if j not in (start,start+1)]
    f = reader.local.uniform
    def totals():
        if start+1<len(events):
            nxt = events[start+1][1]
            for t in choices:
                yield math.fsum(fixed+[-math.log1p(-f(addr,t)),
                                       -math.log1p(-f((t,prefix[t]),nxt))])
        else:
            for t in choices:
                yield math.fsum(fixed+[-math.log1p(-f(addr,t))])
    return gammaincc(y.n,np.fromiter(totals(),float,len(choices)))


def stage(reader,src,vocab,index,initial,allowed):
    tok = reader.local.tok
    raw = words(src.text)
    witness = {t:fresh(tok,initial,t) for t in (True,False)}
    counts = dict(cases=0,enumerated=0,probes=0)
    checked = {str(a):bool(allowed[str(a)]) for a in ALPHAS}
    if not any(checked.values()):
        return dict(index=index,passed=checked,**counts)
    for k in range(len(raw)):
        if not any(checked.values()):
            break
        bank = vocab[k==0]
        def line(w):
            return " ".join(raw[:k]+[w]+raw[k+1:])
        y = layout(tok,line(witness[k==0]))
        slot = y.head.cumsum()
        local = np.flatnonzero(slot==k)
        if len(local)!=1 or y.wc!=len(raw):
            raise ValueError("the witness has to occupy exactly one ID")
        start = int(local[0])
        present = {t for _,t in y.events[start+1:]}
        other = [t for t in bank if t not in present]
        fixed = [e for j,(flag,e) in enumerate(zip(y.head,y.events,strict=True))
                 if flag and j not in (start,start+1)]
        bound = fixed_bounds(reader,src.bits,src.value,len(raw)-1,fixed)
        # A token in the unchanged suffix changes occurrence counts. In that
        # small family we compute the actual decisions, including both widths.
        for t in sorted(present & bank.keys()):
            body = line(bank[t])
            panel = reader.candidates(body)
            for a in ALPHAS:
                if not success(panel,src,a):
                    checked[str(a)] = False
            counts["enumerated"] += 1
        counts["cases"] += len(bank)
        if not other or not any(checked.values()):
            continue
        p0 = marker(reader,y,start,other)
        if not np.isfinite(p0).all():
            raise ValueError("nonfinite marker p")
        for a in ALPHAS:
            if (not bound["stages"][str(a)]["other"] or
                    not np.min(p0)>bound["p"]):
                checked[str(a)] = False
        # Verify the invariant and scalar/vectored marker equality at three
        # distinct positions, including a member with the lowest marker p.
        if k in (0,len(raw)//2,len(raw)-1):
            for i in {0,len(other)-1,int(np.argmin(p0))}:
                text = line(bank[other[i]])
                test = layout(tok,text)
                fixed_again = [e for j,(flag,e) in enumerate(zip(test.head,test.events,strict=True))
                               if flag and j not in (start,start+1)]
                if test.n!=y.n or fixed!=fixed_again:
                    raise ValueError("suffix invariance failed")
                panel = reader.candidates(text)
                if panel[0].p!=p0[i] or any(checked[str(a)] and not success(panel,src,a)
                                             for a in ALPHAS):
                    raise ArithmeticError("direct proof check failed")
                counts["probes"] += 1
    return dict(index=index,passed=checked,**counts)


def run(opt):
    tok = vocabulary(opt.vocab)
    v = dictionary(tok,opt.language)
    first = json.loads((HERE/"certificate.json").read_bytes())["details"]
    if opt.language=="en":
        prior = json.loads((HERE/"single_ru.json").read_bytes())["details"]
    else:
        prior = None
    samples = [r for r in load(opt.results,opt.ballots) if r.russian and r.bits]
    out = []
    tic = time.perf_counter()
    for i,(r,proof) in enumerate(zip(samples,first,strict=True)):
        if (r.channel,r.question,r.bits)!=(proof["group"],proof["question"],proof["bits"]):
            raise ValueError("source mismatch")
        if prior is not None:
            allowed = prior[i]["passed"]
        else:
            allowed = {a:passed and proof["single"]["kept"][a]["other"]==proof["single"]["n"]
                       for a,passed in proof["origin"].items()}
        reader = BoundaryPayload(tok,secret(r.key))
        entry = stage(reader,r,v,i,layout(tok,r.text),allowed)
        entry.update(group=r.channel,question=r.question,bits=r.bits,strict=r.strict)
        out.append(entry)
        print(i, entry["passed"],round(time.perf_counter()-tic,2),flush=True)
    stats = dict(extra_language=opt.language,first=len(v[True]),later=len(v[False]))
    for a in ALPHAS:
        passed = [r for r in out if r["passed"][str(a)]]
        for r in passed:
            if r["cases"]!=len(v[True])+len(v[False])*(len(words(samples[r["index"]].text))-1):
                raise ValueError("incomplete coverage")
        stats[str(a)] = dict(n=len(passed),strict=sum(r["strict"] for r in passed),
                             bits=Counter(r["bits"] for r in passed),
                             cases=sum(r["cases"] for r in passed),
                             enumerated=sum(r["enumerated"] for r in passed),
                             probes=sum(r["probes"] for r in passed))
    print("S38-C2",stats,flush=True)
    opt.out.write_text(json.dumps(dict(summary=stats,details=out),indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("language",choices=("ru","en"))
    for name in ("vocab","results","ballots","out"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
