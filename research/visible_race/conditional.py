"""Reconstruct expected lexical score on an ordinary path without a marking key."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.integrate import quad
from scipy.special import digamma, gammainccinv

from research.clock_race.frozen import versions
from research.visible_race.screen import check, LENGTHS, VIEWS
from research.walsh_clock.replay import decode_prefix, inputs
from wassermark.local_race import LocalRace, VOCAB
from wassermark.prose_generate import ProseWriter, vocabulary
from wassermark.projector import QwenProjector
from wassermark.visible_race import EventProjector, MASK, MODES, VisibleSampler, events, organize
from wassermark.wordcode import lexical_text


SEED = 22701
REPEATS = 12


@dataclass(frozen=True)
class Query:
    position: int
    q: float
    d: int
    won: bool


@lru_cache(maxsize=16384)
def shift(q,d):
    """E[X_e-1 | win], assuming ideal continuous uniforms, equal for all d cells."""
    if not 0 < q <= 1 or d < 1:
        raise ValueError("invalid active group")
    if q==1:
        return 0.
    if d==1:
        if q>1.-1.e-7:
            return (1.-q)*(math.pi**2/6.-1.)
        return float(digamma(1.+1./q)-digamma(2.))
    # v=exp(-x). Integrate a difference so q close to one does not cancel
    # a computed order-one mean. Upper tail exp(-90) is negligible here.
    def integrand(x):
        a,b = -math.expm1(-q*x),-math.expm1(-x)
        return (gammainccinv(d,a)-gammainccinv(d,b))*math.exp(-x)/d
    value,error = quad(integrand,0.,90.,epsabs=1.e-11,limit=150)
    if error>1.e-7*max(1.,abs(value)):
        raise ArithmeticError("quadrature did not converge")
    return float(value)


def loss(q,d):
    """Positive magnitude of the negative losing contribution."""
    if q>1.-1.e-6:
        if d==1:
            return math.pi**2/6.-1.
        # Rare conditional loss. Evaluate the continuous limit via a fresh
        # quadrature over the conditional rank, without subtracting two means.
        def integrand(x):
            factor = -math.expm1(-(1.-q)*x/q)/(1.-q) if q<1 else x
            return factor*math.exp(-x)*(1.-gammainccinv(d,-math.expm1(-x))/d)
        value,error = quad(integrand,0.,90.,epsabs=1.e-10,limit=150)
        if error>1.e-7:
            raise ArithmeticError("loss integral did not converge")
        return float(value)
    return shift(q,d)*q/(1.-q)


class Public:
    """Only deterministic tokenization and indexing operations, no key."""
    address = staticmethod(LocalRace.address)

    def __init__(self, tok):
        self.tok = tok

    def ids(self,text):
        return self.tok.encode(lexical_text(text),add_special_tokens=False).ids


class Recover:
    def __init__(self, tok, mode):
        self.mode = mode
        self.public = Public(tok)
        self.simple = QwenProjector(self.public)
        self.group = EventProjector(self.public)
        self.blank, = tok.encode(" ",add_special_tokens=False).ids
        self.spent = set()
        self.requests = {}

    def record(self,pos,prefix,ids,p,choice):
        """Recover the event requests using only the actual selected token."""
        if any(t>=VOCAB for t in prefix):
            if (self.mode!="gap" or prefix[-1]>=VOCAB or
                    any(t>=VOCAB and t!=MASK for t in prefix)):
                return ()
            prefix = [self.blank if t==MASK else t for t in prefix]
        if self.mode in ("s5","aux"):
            address,codes = self.simple(prefix,ids)
            if self.mode=="s5" and (address in self.spent or codes[choice] is None):
                return ()
            items = [() if c is None else ((address,c),) for c in codes]
        else:
            items = self.group(prefix,ids)
        groups,eligible = organize(p,items,self.requests)
        if self.mode=="s5":
            groups.pop(None,None)
        if len(groups)<2:
            return ()
        if self.mode=="s5":
            self.spent.add(address)
        mass = {k:math.fsum(float(p[j]) for j in group) for k,group in groups.items()}
        total = math.fsum(mass.values())
        winner = ()
        for key,group in groups.items():
            es = eligible[key]
            z = Query(int(pos),mass[key]/total,len(es),choice in group)
            if z.won:
                winner = es
            for event in es:
                if event in self.requests:
                    raise ArithmeticError("repeated event")
                self.requests[event] = z
        return winner


def restore(tok,data,mode,choices,*,verification=None):
    state = Recover(tok,mode)
    history,parts,start = [],[],0
    sep = tok.encode(" ",add_special_tokens=False).ids
    checks = 0
    for (ids,p,order),selected in zip(data,choices,strict=True):
        out = [MASK]*len(ids)
        for j in order:
            prefix = history+out[:j]
            if verification is None:
                index = int(selected[j])
                out[j] = int(ids[j,index])
            else:
                out[j] = verification.draw(p[j],ids[j],prefix)
                index = int(np.flatnonzero(ids[j]==out[j])[0])
            es = state.record(start+j,prefix,ids[j],p[j],index)
            if verification is not None:
                check(es==verification.last,"conditional reconstruction mismatch")
                checks += 1
        parts.append(out)
        start += len(ids)
        history.extend(out+sep)
    return parts,state,checks


def contribution(state,source,length):
    ids = state.public.ids(source)
    visible = set(events(ids))
    n = len(visible)
    check(n and len(ids)==n,"bad event count")
    norm = math.sqrt(n)
    recorded = [z for z in state.requests.values() if z.position<length and z.won]
    observed = [state.requests[e] for e in visible if e in state.requests]
    wins = [z for z in observed if z.won]
    loses = [z for z in observed if not z.won]
    naive = math.fsum(shift(z.q,z.d) for z in recorded)/norm
    positive = math.fsum(shift(z.q,z.d) for z in wins)/norm
    penalty = math.fsum(loss(z.q,z.d) for z in loses)/norm
    return dict(n=n,naive=naive,gain=positive,penalty=penalty,z=positive-penalty,
                matched=len(wins),losing=len(loses),pooled=sum(z.d>1 for z in wins),
                issued=len(recorded),later=sum(z.position>=length for z in observed))


def trial(tok,index,data,repeat):
    select,edit = [np.random.default_rng(seq) for seq in
                   np.random.SeedSequence([SEED,index,repeat]).spawn(2)]
    choices = [[select.choice(len(row),p=row) for row in p] for _,p,_ in data]
    states = {}
    common = None
    for mode in MODES:
        parts,state,_ = restore(tok,data,mode,choices)
        if common is not None:
            check(common==parts,"different paths")
        states[mode] = state
        common = parts
    result = {}
    for length in LENGTHS:
        raw,_ = decode_prefix(tok,common,length)
        base,_,_,removed,forced,_ = versions(tok,raw,edit)
        current = {}
        for tag,text in zip(VIEWS,(base,forced,removed),strict=True):
            current[tag] = {m:contribution(s,text,length) for m,s in states.items()}
        result[str(length)] = current
    return result


def summarize(rows):
    if isinstance(rows[0],dict):
        return {k:summarize([r[k] for r in rows]) for k in rows[0]}
    return mean(rows)


def run(tokenizer,trace,extended,folder,out):
    inputs_all,sha = inputs(tokenizer,trace,extended)
    tok = vocabulary(tokenizer)
    counts,main = {},[]
    folder.mkdir(exist_ok=True,parents=True)
    for i,(name,data) in enumerate(inputs_all):
        checks = 0
        for mode in MODES:
            writer = ProseWriter(tok,np.random.default_rng([SEED,1,i]).bytes(32))
            sampler = VisibleSampler(writer,np.random.default_rng([SEED,2,i]),mode=mode)
            subset = data[:1]
            _,_,n = restore(tok,subset,mode,[None],verification=sampler)
            checks += n
        rows = []
        for j in range(REPEATS):
            path = folder/f"condition-{name}-{j}.json"
            if not path.exists():
                row = trial(tok,i,data,j)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row,allow_nan=False))
                tmp.replace(path)
            row = json.loads(path.read_bytes())
            rows.append(row)
            main.extend(row[str(length)] for length in LENGTHS[:2])
        counts[name] = dict(checked=checks,by_length=summarize(rows))
        print(name,checks,flush=True)
    main = summarize(main)
    a,b = main["clean"]["aux"],main["clean"]["s5"]
    penalty = a["penalty"]-b["penalty"]
    gain = a["gain"]-b["gain"]
    gate = dict(loss_growth=penalty,gain=gain,material=penalty>=.10 and gain>0 and penalty>=.5*gain)
    result = dict(seed=SEED,repeats=REPEATS,sha256=sha,by_source=counts,main=main,gate=gate)
    out.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print(gate)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer","trace","extended","folder","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
