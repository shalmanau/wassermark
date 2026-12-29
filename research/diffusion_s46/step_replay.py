"""S46-K conditional replay. One finite prefix, same 256 EXP draws as S46-T."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from wassermark.word_tracks import M, cutoffs
from wassermark.word_track_race import TrackRace
from wassermark.wordcode import MIN_WORDS, words
from .archive import prior
from .joint import success
from .joint_replay import cutoff
from .reader import ALPHAS, layout
from .step import promote, proposals
from .trace import REPEATS, QwenProjector, documents, draw, project, steps
from .train import tokenizer

THRESHOLDS=np.asarray(cutoffs(3),float)/M
MAX_VOTE=len(THRESHOLDS)
N=46


class Opportunity:
    """One selected head on the observed path, sorted by unconditional class mass."""
    def __init__(self,race,trial,token,aligned):
        p=trial.probs
        heads=sorted((t for t in p if race.starts(t)),key=lambda t:(-p[t],t))
        self.q=np.array(list(p.values()),float)
        self.mask=np.array([race.starts(t) for t in p],bool)
        self.p=np.asarray([p[t] for t in heads])
        self.i=heads.index(trial.target) if trial.target in heads else None
        self.column=list(p).index(trial.target)
        if not aligned:
            self.state="prefix_drift"
        elif trial.target!=token:
            self.state="competitor" if token in p else "independent"
        elif self.i is None:
            raise ArithmeticError("a matched target is always a projected head")
        elif len(heads)==1:
            self.state="singleton_head"
        elif self.p[self.i]==self.p[-1]:
            self.state="no_lighter"
        else:
            self.state="eligible"

    def risk(self,final):
        """Conditional variation bound for a mismatched observation."""
        if self.state not in ("competitor","prefix_drift") or len(self.p)<2 and not final:
            return 0.
        if final:
            return 1.
        if self.i is None:
            return 0.
        p,i=self.p,self.i
        limit=0.
        for start in range(0,MAX_VOTE,20):
            matrix=proposals(p,THRESHOLDS[start:start+20])
            moved=np.minimum(matrix[:,i,:],matrix[:,:,i]).sum(axis=1)
            limit=max(limit,float(moved.max()/p[i]))
        return min(1.,limit)

    def gain(self,d,obs,u,final):
        """Additional probability given the original EXP uniform. Shape matches d."""
        d,obs,u=np.broadcast_arrays(d,obs,u)
        p,i=self.p,self.i
        result=np.zeros_like(d,dtype=float)
        if self.state!="eligible" and not(final and self.state in ("singleton_head","no_lighter")):
            return result
        eligible=(d>obs)&(d<=MAX_VOTE)
        if not np.any(eligible):
            return result
        b=THRESHOLDS[d[eligible]-1]
        if final:
            levels,index=np.unique(b,return_inverse=True)
            before=-np.expm1(np.log(levels)/p[i])
            after=np.array([success(self.q,v,self.mask)[self.column]/p[i] for v in levels])
            if np.any(after<before-2e-8) or np.any(after>1.+2e-8):
                raise ArithmeticError("unstable terminal adjustment")
            change=np.divide(after-before,1.-before,out=np.zeros_like(after),where=before<1.)
            result[eligible]=np.clip(change[index],0.,1.)
        else:
            t=-np.log(u[eligible])/p[i]
            result[eligible]=promote(p,i,b,t)
        return result


def opportunities(race,row,trials,x):
    out=[]
    stats=Counter()
    for j,(address,token) in enumerate(x.cells[:x.n]):
        item=None
        status="inactive"
        trial=trials.get(address)
        if trial is not None:
            prefix=race.tok.decode(row["ids"][:trial.slot],skip_special_tokens=False)
            wc=len(words(prefix))
            if "\ufffd" in prefix or not 2<=wc<48:
                status="ineligible"
            else:
                earlier=layout(race,{},prefix)
                if wc!=j+2:
                    raise ArithmeticError("activation at a different position")
                item=Opportunity(race,trial,token,earlier.cells[:earlier.n]==x.cells[:j])
                status=item.state
                stats["all_classes"]+=len(item.q)
                stats["heads"]+=len(item.p)
                stats["mass_heads"]+=float(item.p.sum())
                if status=="eligible":
                    stats["usable"]+=len(item.p)-item.i-1
                    stats["usable_mass"]+=float(item.p[item.i+1:].sum())
        stats[status]+=1
        out.append(item)
    return out,stats


def conditional(k,z,u,items):
    """Integrate all paths with at most two useful switches, conditional on EXP votes."""
    n,r=z.shape
    if n!=N:
        raise ValueError("the adaptive rule targets 48 words")
    a=np.zeros(r,dtype=int)
    m=np.zeros(r,dtype=int)
    # J-H, K-C, K-C5, K-B, K-B5. For robust tests, W stores
    # probability of an unresolved first switch by its *old* score.
    none=np.ones((5,r))
    W=np.zeros((2,MAX_VOTE+1,r))
    for j,item in enumerate(items):
        old=z[j]
        final=j+1==N
        if W.any():
            # A first promotion on row h ensures clean success. Its residual
            # robust threshold is k-A_j+z_h for each subsequent row j.
            previous,rep=np.nonzero(W.any(axis=0))
            remaining=k-a[rep]+previous
            success_now=old[rep]>=remaining
            W[:,previous[success_now],rep[success_now]]=0.
            previous,rep,remaining=[t[~success_now] for t in (previous,rep,remaining)]
        else:
            previous=rep=remaining=np.empty(0,dtype=int)
        if item is not None:
            terminal=np.where(a<k,k-a,k+m-a)
            dual=terminal if final else np.where(a<k,np.maximum(k-a,m),k+m-a)
            c=terminal if final else k-a
            d=np.concatenate((c,dual,remaining))
            obs=np.concatenate((old,old,old[rep]))
            cells=np.concatenate((u[j],u[j],u[j,rep]))
            moves=item.gain(d,obs,cells,final)
            W[:,previous,rep]*=(1.-moves[2*r:])
            single,both=moves[:r],moves[r:2*r]
            # Limit adaptation by absolute word index, not by the number
            # of successful calls of the projector.
            last_five=j>=N-5
            probs=np.array([single*final,single,single*last_five,both,both*last_five])
            active=np.flatnonzero(a<k)
            W[:,old[active],active]+=none[3:,active]*probs[3:,active]
            none*=1.-probs
        a+=old
        m=np.maximum(m,old)
    clean=1.-none*(a<k)
    robust=1.-none[3:]*(a-m<k)-W.sum(1)
    j_robust=1.-none[0]*(a-m<k)
    # A terminal clean rescue when A_{N-1}<k never survives zeroing.
    j_robust-=(1.-none[0])*(a-z[-1]<k)
    base=np.array([(a>=k).mean(),(a-m>=k).mean()])
    values={"EXP":base,
            "J-H":np.array([clean[0].mean(),j_robust.mean()]),
            "K-C":np.array([clean[1].mean()]),"K-C5":np.array([clean[2].mean()]),
            "K-B":np.array([clean[3].mean(),robust[0].mean()]),
            "K-B5":np.array([clean[4].mean(),robust[1].mean()])}
    for v in values.values():
        if np.any(v<base[:len(v)]-1.e-10) or np.any(v>1.+1.e-10):
            raise ArithmeticError("invalid capped-score law")
    return values


def one(race,table,row):
    start=time.monotonic()
    info,path=row
    seq=steps(path,info)
    trials,_=project(seq,info["ids"],QwenProjector(race))
    rng=np.random.default_rng([46,int.from_bytes(hashlib.sha256(info["file"].encode()).digest()[:8],"big")])
    full=layout(race,table,info["text"])
    x=layout(race,table,info["text"],48)
    sample=draw(full,trials,rng,REPEATS)
    u=sample[0][:x.n]
    z=np.searchsorted(cutoffs(3),np.floor(u*M),side="right")
    items,stats=opportunities(race,info,trials,x)
    risk=np.array([it.risk(j==N-1) if it is not None else 0. for j,it in enumerate(items)])
    cost={"EXP":0.,"J-H":float(risk[-1]) if x.n==N else 0.}
    for mode in ("K-C","K-B"):
        cost[mode]=min(1.,float(risk.sum())) if x.n==N else 1.
        cost[mode+"5"]=min(1.,float(risk[N-5:].sum())) if x.n==N else float(x.n>N-5)
    result=dict(file=info["file"],words=full.wc,stats=stats,cost=cost,
                group=info["model"]+"-"+info["id"][:2]+"-"+info["id"].split("-")[-1])
    for level in ALPHAS:
        k=cutoff(x.n,level) if x.wc>=MIN_WORDS else 10**9
        if x.n==N:
            vals=conditional(k,z,u,items)
        else:
            a=z.sum(axis=0)
            m=z.max(axis=0,initial=0)
            base=np.array([(a>=k).mean(),(a-m>=k).mean()])
            vals={name:base[:1 if name.startswith("K-C") else 2] for name in cost}
        result[str(level)]={name:value.round(10).tolist() for name,value in vals.items()}
    result["seconds"]=time.monotonic()-start
    return result


def summarize(rows):
    by={}
    for group in sorted({r["group"] for r in rows}):
        rr=[r for r in rows if r["group"]==group]
        stats=Counter()
        for r in rr:
            stats.update(r["stats"])
        entry=dict(n=len(rr),stats=stats,short=sum(r["words"]<48 for r in rr))
        for level in ALPHAS:
            key=str(level)
            parts={}
            for name in rr[0]["cost"]:
                rate=np.array([r[key][name] for r in rr])
                cost=np.array([r["cost"][name] for r in rr])[:,None]
                base=np.array([r[key]["EXP"] for r in rr])[:,:rate.shape[1]]
                terminal=np.array([r[key]["J-H"] for r in rr])[:,:rate.shape[1]]
                terminal=np.minimum(1.,terminal+np.array([r["cost"]["J-H"] for r in rr])[:,None])
                lower=np.maximum(0.,rate-cost)
                upper=np.minimum(1.,rate+cost)
                parts[name]={k:v.mean(0).round(8).tolist() for k,v in
                             (("aligned",rate),("delta",rate-base),("lower",lower),("upper",upper),
                              ("min_delta",lower-base),("min_delta_j",lower-terminal))}
            entry[key]=parts
        by[group]=entry
    return by


def main():
    parser=argparse.ArgumentParser()
    for name in ("tokenizer","table","directory","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    race=TrackRace(tokenizer(args.tokenizer),bytes(32))
    table=prior(args.table)
    results=[]
    for row in documents(args.directory):
        item=one(race,table,row)
        results.append(item)
        print(item["file"],item["stats"].get("eligible",0),round(item["seconds"],2),flush=True)
    by=summarize(results)
    for group,x in by.items():
        print(group,[(m,x["0.01"][m]["delta"]) for m in x["0.01"]])
    args.output.write_text(json.dumps(dict(profile="S46-K",repeats=REPEATS,summary=by,rows=results),
                                      indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
