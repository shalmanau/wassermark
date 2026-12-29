"""Measure reachable lexical pairs and recover their conditional clocks on S49."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import gammaincc

from .archive import HERE
from .bridge import Lexicon, MODES, plan, split, transform
from .trace import ALPHAS, REPEATS, UPPER, documents, entropy, steps
from .train import tokenizer


def windows(seq, lex):
    visible, views = {}, []
    for step in seq:
        v = lex.view(visible,step.slot,step.ids)
        if v.prefix != step.allowed:
            raise ValueError("revealed fragments do not match trace")
        views.append(v)
        visible[step.slot] = step.token
    return views


def active(seq, views, mode):
    spent, trials = set(), []
    detail = Counter()
    for i,(step,view) in enumerate(zip(seq,views,strict=True)):
        table = plan(view,step.prob,spent,mode)
        if len(table.q)<2:
            continue
        info = table.live*entropy(np.asarray(list(table.q.values())))
        detail["bits"] += info
        if not step.allowed:
            detail["bits_hidden"] += info
        if table.backward:
            detail["right_available"] += 1
        target = table.codes[step.chosen]
        if target is None:
            continue
        detail["races"] += 1
        detail["hidden"] += int(not step.allowed)
        detail["right"] += int(target in table.backward)
        detail["two"] += int(len(table.pairs[target])==2)
        detail["winner_bits"] -= math.log2(table.q[target])
        spent.update(table.retire(target,mode))
        trials.append((i,target,table))
    return detail,trials


def restore(keys, rounds, mode, minimum, private, rng):
    """Residual conditional law in disclosure order. Keep only the observed edge cells."""
    ix = {key:i for i,key in enumerate(keys)}
    if len(ix)!=len(keys):
        raise ValueError("duplicate receiver edges")
    payments = np.zeros_like(private)
    times = private.copy()
    retired, won, charged = set(),set(),set()
    for i,winner,trial in rounds:
        for x,group in trial.pairs.items():
            watched = [e for e in group if e in ix]
            if not watched:
                continue
            if retired.intersection(watched):
                raise ValueError("reused a retired edge")
            elapsed = trial.q[x]*minimum[i]
            if winner == x:
                won.update(watched)
            if len(group)==1:
                idx = ix[group[0]]
                payments[idx] += elapsed
                if x == winner:
                    times[idx] = 0.
                elif mode=="F4":
                    charged.update(watched)
                    continue
            else:
                duration = elapsed if x==winner else elapsed+rng.exponential(size=len(elapsed))
                u = rng.random(size=len(duration))
                u = np.maximum(u,2.**-54)
                pieces = split(duration,u)
                for e,piece in zip(group,pieces,strict=True):
                    if e in ix:
                        times[ix[e]] = piece
            retired.update(watched)
    # Private times remain independent Exp(1) for still-open cells and for
    # singleton losers in the non-reusing modes, conditional on all payments.
    return times+payments,dict(loaded=len(charged),reclaimed=len(charged & won),won=len(won))


def measure(lex,row,seq,replay=True):
    wc,keys = lex.edges(row["text"])
    short,shortkeys = lex.edges(row["text"],48)
    if keys[:len(shortkeys)]!=shortkeys:
        raise ValueError("prefix mismatch")
    views = windows(seq,lex)
    seed = int.from_bytes(hashlib.sha256(row["file"].encode()).digest()[:8],"big")
    rng = np.random.default_rng([4604,seed])
    minimum = rng.exponential(size=(len(seq),REPEATS))
    private = rng.exponential(size=(len(keys),REPEATS))
    out = dict(file=row["file"],words=wc,edges=len(keys),
               family=row["model"]+"-"+row["id"][:2]+"-"+row["id"].split("-")[-1])
    for mode in MODES:
        stats,rounds = active(seq,views,mode)
        summary = dict(stats)
        if replay:
            local = np.random.default_rng([4604,seed,10+MODES.index(mode)])
            clocks,usage = restore(keys,rounds,mode,minimum,private,local)
            summary.update(usage)
            if not np.all(np.isfinite(clocks)) or np.any(clocks<=0):
                raise ArithmeticError("nonfinite reconstructed clocks")
            signal = transform(clocks)
            for tag,count,n in (("full",wc,len(keys)),("48",short,len(shortkeys))):
                p = (gammaincc(n,signal[:n].sum(axis=0))+n*2.**-53
                     if n and count>=8 else np.ones(REPEATS))
                summary[tag] = [int((p<=a).sum()) for a in ALPHAS]
        out[mode] = summary
    return out


def summarize(rows):
    out = {}
    for family in sorted({r["family"] for r in rows}):
        rr = [r for r in rows if r["family"]==family]
        summary = dict(n=len(rr),words=sum(r["words"] for r in rr),edges=sum(r["edges"] for r in rr))
        for mode in MODES:
            total = {}
            for name in sorted(set().union(*(r[mode] for r in rr))):
                if name in ("48","full"):
                    total[name] = (np.mean([r[mode][name] for r in rr],axis=0)/REPEATS).round(6).tolist()
                else:
                    value = sum(r[mode].get(name,0) for r in rr)
                    total[name] = round(value,6)
            total["new_answers"] = sum(bool(r[mode].get("hidden") or r[mode].get("right")) for r in rr)
            summary[mode] = total
        out[family] = summary
    return out


def archive(lex):
    rows = json.loads((HERE.parent/"word_boundary_en/answers.json").read_bytes())
    summary = {}
    for m in ("ar","fast"):
        selected = [r for r in rows if r["model"]==m and r["arm"]=="tracks"]
        assert len(selected)==12
        cases = [lex.edges(r["text"]) for r in selected]
        hidden = sum(r["off_prefix"] for r in selected)
        summary[m] = dict(n=len(cases),total=sum(r["decisions"] for r in selected),hidden=hidden,
                          bits_hidden_upper=UPPER*hidden,words=sum(w for w,_ in cases),
                          unique=sum(len(e) for _,e in cases))
    return summary


def run(lex, directory, output, replay):
    rows = []
    for row,path in documents(directory):
        seq = steps(path,row)
        out = measure(lex,row,seq,replay)
        out["sha"] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(out)
    report = summarize(rows)
    if replay and "fast-en-existing" in report and report["fast-en-existing"]["F4"]["new_answers"]<2:
        raise ValueError("reachability gate failed, do not report the simulation")
    output.write_text(json.dumps(dict(profile="S46-F",archive=archive(lex),repeats=REPEATS if replay else 0,
                                    summary=report,rows=rows),indent=1,allow_nan=False)+"\n")
    for g,r in report.items():
        print(g,"new",r["F4"]["new_answers"],"hidden",r["F4"].get("hidden",0),
              "right",r["F4"].get("right",0),"power",*(r[m].get("48") for m in MODES))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer",type=Path)
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    run(Lexicon(tokenizer(args.tokenizer)),args.directory,args.output,args.replay)


if __name__=="__main__":
    main()
