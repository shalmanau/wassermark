"""S46-L controlled EXP. An alternative never shares a cell with a selected ID."""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import betainc, gammaincc, gammainccinv, gammaln

from research.payload_boundary.reader import KEYS, secret
from wassermark.word_track_race import TrackRace
from wassermark.wordcode import MIN_WORDS
from .archive import REFERENCE, prior
from .reader import ALPHAS, layout
from .trace import REPEATS, QwenProjector, documents, draw, project, steps
from .train import tokenizer

ETA = (0., .125, .03125, .5)
HERE = Path(__file__).parent


@lru_cache(maxsize=24)
def mixture(n,eta):
    """Positive negative-binomial weights for the finite gamma mixture prefix."""
    if n<1 or not 0<eta<1:
        raise ValueError("unexpected gamma mixture parameters")
    last = max(1,int(np.ceil((n*(1-eta)+12*np.sqrt(n*(1-eta))+40)/eta)))
    while betainc(last+1,n,1.-eta)>1.e-18:
        last *= 2
    excess = float(betainc(last+1,n,1.-eta))
    idx = np.arange(last+1,dtype=float)
    logmass = (gammaln(n+idx)-gammaln(n)-gammaln(1+idx)
               +n*np.log(eta)+idx*np.log1p(-eta))
    weights = np.exp(logmass-np.max(logmass))
    weights *= (1.-excess)/np.sum(weights)
    return idx,weights,excess


def survival(n,k,eta,s):
    if n<1 or k<0 or not 0<=eta<=1:
        raise ValueError("invalid shape or scale")
    if s<=0:
        return 1.
    if eta==0 or k==0:
        return float(gammaincc(n,s))
    if eta==1:
        return float(gammaincc(n+k,s))
    idx,weights,excess = mixture(n,eta)
    total = weights@gammaincc(n+k+idx,s/eta)
    return min(1.,float(total+excess))


@lru_cache(maxsize=4096)
def cutoff(n,k,eta,alpha):
    """Return a score threshold at a pre-specified upper-tail probability."""
    if n<1 or k<0 or not 0<alpha<1 or not 0<=eta<=1:
        raise ValueError("invalid quantile")
    u = alpha-(n+k*int(eta>0))*2.**-53
    if u<=1.e-18:
        return np.inf
    if eta==0 or k==0:
        return float(gammainccinv(n,u))
    if eta==1:
        return float(gammainccinv(n+k,u))
    low = float(gammainccinv(n,u))
    high = float(gammainccinv(n+k,u))
    return float(brentq(lambda v:survival(n,k,eta,v)-u,low-1.e-8,high+1.e-8))


def choices(x):
    """At most one control per row. The order follows the frozen OPUS counts."""
    first = {}
    seen = set(x.cells[:x.n])
    for i,(a,t) in enumerate(x.cells[x.n:],x.n):
        if (a,t) in seen:
            raise ValueError("cell collision")
        first.setdefault(a,i)
        seen.add((a,t))
    assert len({a for a,t in x.cells[:x.n]})==x.n
    return first


def count(n,k,X,Y,eta_values):
    if n<1:
        return {str(eta):[0,0] for eta in eta_values}
    return {str(eta):[int(np.count_nonzero(X+eta*Y>=cutoff(n,k,eta,alpha))) for alpha in ALPHAS]
            for eta in eta_values}


def real(race,table,text,limit,etas):
    x = layout(race,table,text,limit)
    if x.wc<MIN_WORDS:
        raise ValueError("short control")
    selected = choices(x)
    stat = -sum(np.log1p(-race.uniform(a,t)) for a,t in x.cells[:x.n])
    extra = -sum(np.log(race.uniform(*x.cells[i])) for i in selected.values())
    return dict(n=x.n,k=len(selected),counts=count(x.n,len(selected),stat,extra,etas))


def lower_bound(winner_ratios,c):
    """Rigorous in real arithmetic. Report as a numerical sign check."""
    r = np.asarray(winner_ratios,dtype=float)
    if not len(r):
        return 0.
    # Solve on the log scale to handle a single informative row.
    log_r = np.log(r)
    top = float(np.max(log_r))
    root = brentq(lambda z:float(np.logaddexp(0.,log_r-z).sum()-c),top-c-1.,top+np.log(len(r)/c)+2.)
    return float(r@np.logaddexp(0.,root-log_r))


def simulated(x,full,sample,used,alternatives):
    u = sample[0]
    lookup = {pair:i for i,pair in enumerate(full.cells)}
    selected = choices(x)
    ids = np.asarray([lookup[x.cells[i]] for i in selected.values()],dtype=int)
    k = len(ids)
    X = -np.log1p(-u[:x.n]).sum(axis=0)
    Y = -np.log(u[ids]).sum(axis=0)
    Y_oracle = np.zeros_like(X)
    b = active = known = 0
    mass = 0.
    ratios = []
    for a,t in x.cells[:x.n]:
        trial = used.get(a)
        if trial is None:
            continue
        if a in alternatives:
            known += 1
            Y_oracle += alternatives[a]
        if a not in selected:
            continue
        j = x.cells[selected[a]][1]
        q = trial.probs.get(j,0.)
        mass += q
        active += int(q>0)
        b += int(j == trial.target)
        if trial.target == t and q>0:
            ratios.append(q/trial.probs[t])
    bound = [lower_bound(ratios,gammainccinv(x.n,alpha))-b for alpha in ALPHAS] if x.n else [0.,0.]
    counts = count(x.n,k,X,Y,ETA)
    oracle = count(x.n,known,X,Y_oracle,ETA)
    if x.wc<MIN_WORDS:
        counts = oracle = count(0,0,X,Y,ETA)
    return dict(n=x.n,k=k,active=active,mass=mass,error=b,oracle_n=known,
                derivative_bound=bound,counts=counts,oracle=oracle)


def trace(race,table,root):
    rows = []
    projector = QwenProjector(race)
    for row,path in documents(root):
        seq = steps(path,row)
        trials,_ = project(seq,row["ids"],projector)
        rng = np.random.default_rng([46,int.from_bytes(hashlib.sha256(path.name.encode()).digest()[:8],"big")])
        observed = layout(race,table,row["text"])
        alternatives = {}
        sample = draw(observed,trials,rng,REPEATS,aux=alternatives)
        group = row["model"]+"-"+row["id"][:2]+"-"+row["id"].split("-")[-1]
        for tag,x in (("full",observed),("48",layout(race,table,row["text"],48))):
            out = simulated(x,observed,sample,trials,alternatives)
            rows.append(dict(file=path.name,group=group+"/"+tag,**out))
    return rows


def archived(tok,table):
    rows = []
    for name,lang in (("word_boundary","ru"),("word_boundary_en","en")):
        path = HERE.parent/name/"answers.json"
        for r in json.loads(path.read_bytes()):
            if r["arm"]!="tracks":
                continue
            race = TrackRace(tok,secret(r["key"]))
            for size in (48,None):
                result = real(race,table,r["text"],size,ETA)
                rows.append(dict(source=r["source"],group=lang+"-"+r["model"]+"/"+str(size or "full"),**result))
    return rows


def negative(tok,table,corpus):
    n = REFERENCE["half"]
    races = [TrackRace(tok,secret(k)) for k in KEYS]
    rows = []
    for group in ("human","chat","wiki"):
        path = corpus/(group+".json")
        if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE["groups"][group]["sha"]:
            raise ValueError("null source mismatch")
        sample = json.loads(path.read_bytes())
        assert len(sample)==2*n
        for j,(_,text) in enumerate(sample[n:]):
            result = real(races[j%len(races)],table,text,48,(0.,.125))
            rows.append(dict(group=group,**result))
    return rows


def summarize(rows, conditional):
    out = {}
    for g in sorted({r["group"] for r in rows}):
        rr = [r for r in rows if r["group"]==g]
        result = dict(texts=len(rr),n=sum(r["n"] for r in rr),k=sum(r["k"] for r in rr))
        for mode in (("counts","oracle") if conditional else ("counts",)):
            totals = {eta:np.sum([r[mode][eta] for r in rr],axis=0) for eta in rr[0][mode]}
            divisor = len(rr)*REPEATS if conditional else 1
            result[mode] = {eta:(np.round(s/divisor,6) if conditional else s).tolist() for eta,s in totals.items()}
        if conditional:
            for tag in ("mass","active","error","oracle_n"):
                result[tag] = round(sum(r[tag] for r in rr),6)
            result["derivative_positive"] = [sum(r["derivative_bound"][i]>0 for r in rr) for i in (0,1)]
        out[g] = result
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer",type=Path)
    parser.add_argument("table",type=Path)
    parser.add_argument("output",type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--traces",type=Path)
    mode.add_argument("--null",type=Path)
    args = parser.parse_args()
    tok,table = tokenizer(args.tokenizer),prior(args.table)
    if args.traces:
        rows = trace(TrackRace(tok,bytes(32)),table,args.traces)
    elif args.null:
        rows = negative(tok,table,args.null)
    else:
        rows = archived(tok,table)
    out = summarize(rows,bool(args.traces))
    args.output.write_text(json.dumps(dict(profile="S46-L",summary=out,rows=[] if args.null else rows),
                                      indent=1,allow_nan=False)+"\n")
    for group,summary in out.items():
        print(group,summary)


if __name__=="__main__":
    main()
