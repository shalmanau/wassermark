"""S63-C. Forward-local optimal deferral before the next random draw."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np

from research.trace_s49.audit import check_text, verify_rows
from .archive import SOURCE, collision, digest, jobs, lexical_mass, load_tokenizer, timeline

HERE=Path(__file__).parent
PRICES=(.001,.01,.1)


@dataclass(frozen=True)
class Slot:
    position: int
    mass: dict
    mode: str | None
    confidence: float
    ready: bool
    actual: str | None

    def labels(self):
        yield from self.mass.items()
        other=1.-math.fsum(self.mass.values())
        if other < -1e-10:
            raise ValueError("invalid mass")
        if other>0:
            yield None,other


def adjacent(slots,j):
    return j>0 and slots[j-1].position+1==slots[j].position


def within(slots,j,prior):
    if prior is not None and adjacent(slots,j):
        return slots[j].mass.get(prior,0.)
    return 0.


def optimize(slots,price,*,prefix=False):
    """Minimum conditional loss given earlier observed choices, before own draw.

    dp is the cost-to-go V and b is the conditional expected future cost after
    committing. A gap resets the edge (no collision), not the tail constraint.
    """
    if not slots or price<0:
        raise ValueError('bad input')
    n=len(slots)
    limits=[math.inf]*n
    dp={None:0.}
    for j in range(n-1,-1,-1):
        after=math.fsum(p*dp.get(label,dp[None]) for label,p in slots[j].labels())
        if j==0:
            return limits,after
        reject=price*(n-j) if prefix else price+dp[None]
        limits[j]=reject-after
        labels=[None]
        if adjacent(slots,j):
            labels.extend(slots[j-1].mass)
        dp={w:min(reject,after+within(slots,j,w)) for w in labels}
    raise AssertionError("unreachable")


def static(slots,price):
    """All subset and all prefix oracles, and lower cost fixed-action baselines."""
    n=len(slots)
    pairs=[(0.,0.)]
    for j in range(1,n):
        pairs.append(collision(slots[j-1].mass,slots[j].mass) if adjacent(slots,j) else (0.,0.))

    def loss(mask):
        dropped=n-sum(mask)
        risk=math.fsum(pairs[j][0] for j in range(1,n) if mask[j-1] and mask[j])
        return risk+price*dropped,dropped

    allsets=[(True,)+t for t in itertools.product((True,False),repeat=n-1)]
    out={"none":(True,)*n, "oracle":min(allsets,key=loss),
         "oracle_prefix":min([(True,)*k+(False,)*(n-k) for k in range(1,n+1)],key=loss),
         "confidence":(True,)+tuple(s.confidence>.99 for s in slots[1:])}
    for name in ('separate','modes','product','floor'):
        picks=[True]
        for j in range(1,n):
            active=adjacent(slots,j) and picks[-1]
            conflicts={
                'separate':True,
                'modes':slots[j].mode is not None and slots[j].mode==slots[j-1].mode,
                'product':pairs[j][0]>price,
                'floor':pairs[j][1]>price,
            }
            picks.append(not (active and conflicts[name]))
        out[name]=tuple(picks)
    return out


@dataclass(frozen=True)
class Policy:
    fixed: tuple | None=None
    limits: tuple | list | None=None
    prefix: bool=False

    def keep(self,slots,j,prior,hole):
        if self.fixed is not None:
            return self.fixed[j]
        if not j:
            return True
        if hole and self.prefix:
            return False
        return within(slots,j,prior)<=self.limits[j]+1e-15


def policies(slots,price):
    d,b=optimize(slots,price)
    d2,b2=optimize(slots,price,prefix=True)
    opts={k:Policy(fixed=v) for k,v in static(slots,price).items()}
    opts.update(adaptive=Policy(limits=d),dynamic_prefix=Policy(limits=d2,prefix=True),
                threshold=Policy(limits=[price]*len(slots)),
                threshold_prefix=Policy(limits=[price]*len(slots),prefix=True),
                tail_price=Policy(limits=[price*(len(slots)-j) for j in range(len(slots))],prefix=True))
    return opts,b,b2


def evaluate(slots,price,policy,doubles=()):
    """Exact state propagation. Remember an earlier deferral even across a gap."""
    laws=[{None:1.},{}]
    risk=defer=closed=after_gap=0.
    prior=None
    hole=False
    held=set()
    for j,s in enumerate(slots):
        commit=[0.,0.]
        skip=0.
        for gap,law in enumerate(laws):
            for w,p in law.items():
                if policy.keep(slots,j,w,gap):
                    commit[gap]+=p
                    risk+=p*within(slots,j,w)
                else:
                    skip+=p
        after_gap+=commit[1]
        if s.ready:
            closed+=commit[1]
        defer+=skip
        laws=[{x:p*v for x,p in s.labels()} if v else {} for v in commit]
        if skip:
            laws[1][None]=laws[1].get(None,0.)+skip
        if policy.keep(slots,j,prior,hole):
            prior=s.actual
        else:
            prior=None
            hole=True
            held.add(s.position)
    affected=sum(bool(held.intersection(pair)) for pair in doubles)
    return dict(risk=risk,delayed=defer,loss=risk+price*defer,calls=math.fsum(laws[1].values()),
                after_gap=after_gap,closed=closed,observed_delayed=len(held),touched=affected)


def compare(slots,price,doubles=()):
    opts,b,b2=policies(slots,price)
    out={name:evaluate(slots,price,policy,doubles) for name,policy in opts.items()}
    for name in out:
        if out[name]['loss']<b-1e-11:
            raise AssertionError("suboptimal free policy")
        if name.endswith('_prefix') or name=='tail_price':
            if out[name]["loss"]<b2-1e-11 or out[name]['after_gap']!=0.:
                raise AssertionError("invalid prefix policy")
    if abs(out['adaptive']['loss']-b)>1e-11 or abs(out['dynamic_prefix']['loss']-b2)>1e-11:
        raise AssertionError("inconsistent optimum")
    return out


def groups(tok,root):
    @lru_cache(maxsize=180000)
    def word(t):
        label=tok.id_to_token(t)
        return label[1:].lower() if re.fullmatch("Ġ[A-Za-z]+",label) else None

    for name,path,tag in (('fast7','paired/profile','paired'),('fast15','fastcpu','fastcpu')):
        files=json.loads((SOURCE/f"audit_{tag}.json").read_bytes())['files']
        series=root/path/'fast.jsonl'
        if digest(series)!=files[series.name]:
            raise ValueError("wrong original")
        for job,item in zip(jobs(),map(json.loads,series.read_bytes().splitlines()),strict=True):
            check_text(tok,item,job)
            file=root/path/item['file']
            if digest(file)!=files[file.name]:
                raise ValueError("wrong trace")
            with np.load(file,allow_pickle=False) as data:
                steps=verify_rows(data,item)
                confidence=data['confidence']
            visible=sorted((s for s in steps if s.visible),key=lambda s:s.slot)
            _,pairs,_=timeline(tok,visible)
            doubles=[(d['left'],d['right']) for d in pairs if d['same'] and not d['exceptional']]
            local=[]
            for f,members in itertools.groupby(enumerate(steps),key=lambda x:x[1].forward):
                if f==steps[-1].forward:
                    continue
                group=list(members)
                if len(group)<2:
                    continue
                if any(not s.visible for _,s in group):
                    raise ValueError("unexpected invisible slot")
                slots=[Slot(s.slot,lexical_mass(s,word),word(s.options[0]),float(confidence[i]),
                            s.ready,word(s.token)) for i,s in group]
                local.append(slots)
            yield name,item,local,doubles


def aggregate(root,model):
    tok=load_tokenizer(model)
    result={}
    for name,item,collection,doubles in groups(tok,root):
        group=result.setdefault(name,dict(overview=Counter(),policies={},rows=[]))
        overview=Counter(tokens=item['tokens'],all_calls=item['forwards'],
                         studied_calls=len(collection),triples=sum(len(a)>=3 for a in collection),
                         slots=sum(map(len,collection)),double=len(doubles),
                         adjacencies=sum(adjacent(a,j) for a in collection for j in range(1,len(a))))
        group["overview"].update(overview)
        base={}
        for price in PRICES:
            totals=group["policies"].setdefault(str(price),{})
            local={}
            for slots in collection:
                for k,v in compare(slots,price,doubles).items():
                    totals.setdefault(k,Counter()).update(v)
                    local.setdefault(k,Counter()).update(v)
            if price==.01:
                base=local
        group["rows"].append(dict(id=item['id'],overview=overview,
                                  main={k:base[k] for k in ("none","adaptive","dynamic_prefix",
                                                           "threshold","threshold_prefix")}))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('s49',type=Path)
    cli.add_argument('model',type=Path)
    cli.add_argument('--out',type=Path,default=HERE/'guard.json')
    args=cli.parse_args()
    output=aggregate(args.s49,args.model)
    args.out.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    for key,group in output.items():
        print(key,group['overview'])
        for price,policies_for_price in group['policies'].items():
            for kind,scores in policies_for_price.items():
                print(price,kind,*[round(scores[k],6) for k in ('risk','delayed','loss','calls','closed','touched')])
