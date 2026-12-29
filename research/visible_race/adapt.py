"""S22b2 and S22c, conditional on neutral sampled histories with fresh fields."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainccinv

from research.clock_race.frozen import versions
from research.visible_race.conditional import Recover, shift
from research.visible_race.screen import check, LENGTHS, LEVELS, VIEWS
from research.walsh_clock.replay import decode_prefix, inputs
from wassermark.prose_generate import vocabulary
from wassermark.visible_race import MASK, events
from wassermark.wordcode import lexical_text


SEED,REPEATS,DRAWS = 22801,8,256
CAPS = (1.5,2.,3.,math.inf)
COSTS = np.array([0.,.25,.5,.75,.9,.95,1.])
DOMAINS = (1,2,4,8)


def fisher(t):
    return -np.log(-np.expm1(-t))


def neutral(tok,data,rng):
    state = Recover(tok,"s5")
    history,parts,start = [],[],0
    release, stable = {},()
    sep = tok.encode(" ",add_special_tokens=False).ids
    for ids,p,order in data:
        out = [MASK]*len(ids)
        for j0 in order:
            j = int(j0)
            prefix = history+out[:j]
            choice = int(rng.choice(len(p[j]),p=p[j]))
            out[j] = int(ids[j,choice])
            win = state.record(start+j,prefix,ids[j],p[j],choice)
            if not win:
                continue
            raw = tok.decode(prefix,skip_special_tokens=False)
            terms = lexical_text(raw).split()[:-1]
            done = events(state.public.ids(" ".join(terms)))
            check(done[:len(stable)]==stable,"unstable prefix")
            check(win[0][0] not in {e[0] for e in done},"leader looked at future row")
            release[start+j] = len(done)
            stable = done
        parts.append(out)
        start += len(ids)
        history.extend(out+sep)
    full,_ = decode_prefix(tok,parts,start)
    final = events(state.public.ids(full))
    check(final[:len(stable)]==stable,"unstable final path")
    catalog = defaultdict(list)
    for event,z in state.requests.items():
        check(z.d==1,"unexpected pooling")
        catalog[z.position].append((event,z))
    check(list(catalog)==list(release),"different reveal orders")
    return state.public,parts,final,catalog,release


def register(tok,public,parts,final,edit):
    columns = dict.fromkeys(final)
    indices = {}
    for length in LENGTHS:
        raw,_ = decode_prefix(tok,parts,length)
        base,_,_,removed,forced,_ = versions(tok,raw,edit)
        for name,text in zip(VIEWS,(base,forced,removed),strict=True):
            labels = events(public.ids(text))
            check(len(labels)==len(set(labels)),"duplicate observed address")
            columns.update(dict.fromkeys(labels))
            indices[length,name] = labels
    cols = {k:i for i,k in enumerate(columns)}
    return cols,{k:np.asarray([cols[x] for x in v]) for k,v in indices.items()}


def dual_at_step(q,candidate,values):
    """For each realized field, upper bound the gain minus lambda times price."""
    cost = np.log(q[candidate])-np.log(q)
    gain = values-values[candidate]
    permitted = np.flatnonzero((cost>0)&(np.max(gain,axis=1)>0))
    upper = np.zeros((len(CAPS),len(COSTS),values.shape[1]))
    for j in permitted:
        if np.max(gain[j])>cost[j]+1.e-10:
            raise ArithmeticError("pointwise upper bound failed")
        start = int(np.searchsorted(CAPS,math.exp(cost[j]) if cost[j]<700 else math.inf))
        surplus = gain[j,None,:]-cost[j]*COSTS[:,None]
        np.maximum(upper[start:],surplus,out=upper[start:])
    return upper


def coupled(catalog,release,cols,rng,n=DRAWS):
    """One conditional field plus indexed draws independent of the active domain."""
    increments = {length:np.zeros((len(CAPS),len(COSTS),n)) for length in LENGTHS}
    active = np.full((n,len(cols)),np.nan)
    slots = []
    for pos,row in catalog.items():
        q = np.array([z.q for _,z in row])
        check(abs(q.sum()-1.)<2.e-12,"bad masses")
        j, = [i for i,(_,z) in enumerate(row) if z.won]
        minimum = rng.exponential(size=n)
        times = rng.exponential(size=(len(row),n))
        times[j] = 0.
        times += q[:,None]*minimum
        x = fisher(times)
        if pos<max(LENGTHS):
            upper = dual_at_step(q,j,x)
            for length in LENGTHS:
                if pos<length:
                    increments[length] += upper
        chosen = []
        for i,(event,_) in enumerate(row):
            if event in cols:
                col = cols[event]
                check(col>=release[pos],"future event has already been inspected")
                check(np.isnan(active[:,col]).all(),"address reused")
                active[:,col] = x[i]
                chosen.append(col)
        if chosen:
            slots.append((release[pos],chosen))
    add = {}
    for length,total in increments.items():
        add[length] = (total+.06*length*COSTS[None,:,None]).min(axis=1)
        check(np.all(np.diff(add[length],axis=0)>=-1.e-10),"cost bounds not nested")
        check(add[length].max()<=.06*length+1.e-9,"global cost bound")
    null = rng.exponential(size=(n,max(DOMAINS),len(cols)))
    return active,slots,null,add


def lead(active,slots,null,domains):
    """Choose one domain for each race, using only previous stable prefix scores."""
    values = null[:,:domains,:].copy()
    rows = np.arange(len(values))
    running = np.zeros((len(values),domains))
    prev = 0
    for first,indices in slots:
        if first>prev:
            running += values[:,:,prev:first].sum(axis=2)
            prev = first
        leader = running.argmax(axis=1)
        for col in indices:
            values[rows,leader,col] = active[:,col]
    return values


def trial(tok,index,data,repeat):
    select,edit,rng = [np.random.default_rng(seq) for seq in
                       np.random.SeedSequence([SEED,index,repeat]).spawn(3)]
    public,parts,final,catalog,release = neutral(tok,data,select)
    cols,indices = register(tok,public,parts,final,edit)
    active,slots,null,add = coupled(catalog,release,cols,rng)
    scores = {}
    for d in DOMAINS:
        field = lead(active,slots,null,d)
        scores[d] = {k:field[:,:,idx].sum(axis=2).max(axis=1) for k,idx in indices.items()}
    result = {}
    for (length,name),idx in indices.items():
        n = len(idx)
        target = result.setdefault(str(length),{})
        obs = target[name] = dict(n=n,levels={})
        for alpha in LEVELS:
            counts = {f"d{d}":int((scores[d][length,name]>=gammainccinv(n,alpha/(3*d))).sum())
                      for d in DOMAINS}
            needed = gammainccinv(n,alpha/3)-scores[1][length,name]
            for cap,bound in zip(CAPS,add[length],strict=True):
                counts[f"cap{cap:g}"] = int((bound>=needed).sum())
            obs["levels"][str(alpha)] = counts
    for length in LENGTHS:
        result[str(length)]["mean_bound"] = add[length].mean(axis=1).tolist()
    return result


def aggregate(rows):
    n = len(rows)*DRAWS
    result = dict(n=n)
    for view in VIEWS:
        aggregated = result[view] = {}
        for alpha in map(str,LEVELS):
            metrics = [r[view]["levels"][alpha] for r in rows]
            counts = {k:sum(m[k] for m in metrics) for k in metrics[0]}
            delta = {k:(v-counts["d1"])/n for k,v in counts.items()}
            aggregated[alpha] = dict(counts=counts,gain=delta)
    result["mean_bound"] = np.mean([r["mean_bound"] for r in rows],axis=0).tolist()
    return result


def artificial():
    n,samples = 128,8192
    constant = .66
    marked = brentq(lambda p:shift(p,1)-2*shift(constant,1),.01,.99)
    result = dict(n=n,samples=samples,q=constant,q_half=marked)
    rng = np.random.default_rng([SEED,9001])
    times = rng.exponential(size=(samples,n))
    null = rng.exponential(size=(samples,max(DOMAINS),n))
    for mode,q in [("constant",[constant]*n),("first",[marked]*(n//2)+[1.]*(n//2)),
                   ("last",[1.]*(n//2)+[marked]*(n//2))]:
        active = fisher(times*np.asarray(q)[None,:])
        current = result[mode] = {}
        for d in DOMAINS:
            scores = lead(active,[(i,[i]) for i in range(n)],null,d).sum(axis=2).max(axis=1)
            current[str(d)] = {str(a):int((scores>=gammainccinv(n,a/(3*d))).sum())
                               for a in LEVELS}
    return result


def run(tokenizer,trace,extended,folder,out):
    inputs_all,sha = inputs(tokenizer,trace,extended)
    tok = vocabulary(tokenizer)
    counts,main = {},[]
    folder.mkdir(exist_ok=True,parents=True)
    for i,(name,data) in enumerate(inputs_all):
        rows = []
        for j in range(REPEATS):
            path = folder/f"adapt-{name}-{j}.json"
            if not path.exists():
                row = trial(tok,i,data,j)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row,allow_nan=False))
                tmp.replace(path)
            row = json.loads(path.read_bytes())
            rows.append(row)
            main.extend(row[str(length)] for length in LENGTHS[:2])
        counts[name] = {str(length):aggregate([r[str(length)] for r in rows])
                        for length in LENGTHS}
        print(name,flush=True)
    main = aggregate(main)
    gates = {}
    for tag in ("cap3","d4"):
        a = main["clean"]["0.001"]["gain"][tag]
        b = main["forced"]["0.001"]["gain"][tag]
        gates[tag] = dict(clean=a,forced=b,qualified=a>=.04 and b>=.08)
    result = dict(seed=SEED,repeats=REPEATS,draws=DRAWS,sha256=sha,by_source=counts,
                  main=main,gate=gates,artificial=artificial())
    out.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print(gates)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer","trace","extended","folder","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
