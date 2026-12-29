"""Replay S5-L without changing the generation path. Collect group laws on active cells."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from research.walsh_clock.replay import SEED,inputs
from wassermark.qwen25 import MASK
from wassermark.walsh_clock import WEIGHTS
from wassermark.walsh_local import LocalClasses,WalshLocal
from .coupling import slot

FOLDER = Path(__file__).parent
BETA = np.arange(1,32)/32
GROUPS = ("ar","fast","long")


class Tap:
    """Observe the canonical groups returned by the original projector."""

    def __init__(self,project):
        self.project = project
        self.last = None

    def __call__(self,prefix,ids):
        result = self.project(prefix,ids)
        self.last = result[1]
        return result

    def q(self,prob):
        assert self.last is not None
        mass = defaultdict(float)
        for group,p in zip(self.last,prob,strict=True):
            if group is not None and p>0:
                mass[group] += float(p)
        assert len(mass)>=2
        q = np.array(list(mass.values()))
        return q/q.sum()


def trace(classes,group,data,repeat):
    seeds = np.random.SeedSequence([SEED,group,8,repeat]).spawn(4)
    field,payload,coins,_ = [np.random.default_rng(s) for s in seeds]
    key = field.bytes(32)
    message = int(payload.integers(1<<8))
    sender = WalshLocal(classes,key,bits=8,message=message)
    sampler = sender.sampler(coins)
    tap = sampler.project = Tap(sampler.project)
    sep = classes.tok.encode(" ",add_special_tokens=False).ids
    history,slots = [],[]
    for ids,prob,order in data:
        out = [MASK]*len(ids)
        laws = [None]*len(ids)
        for t in order:
            prefix = history + out[:t]
            k = len(sampler.counts)
            tap.last = None
            out[t] = sampler.draw(prob[t],ids[t],prefix)
            if len(sampler.counts)>k:
                laws[t] = tap.q(prob[t])
        slots.extend(laws)
        history.extend(out+sep)
    assert sum(x is not None for x in slots)==len(sampler.counts)
    return slots


def rows(laws):
    stats = [slot(q,WEIGHTS) for q in laws if q is not None]
    batch = {key:np.asarray([row[key] for row in stats]) for key in stats[0]}
    batch["total"] = len(laws)
    return batch


def mean_batch(data):
    return {k:x.mean(axis=0) for k,x in data.items() if k!="total"}


def choose(groups):
    g = {k:np.mean([mean_batch(item)[k] for item in groups],axis=0)
         for k in ("g_tail","opt_tail","g_pmf")}
    null = 1.-BETA
    sd = np.sqrt(null*BETA)
    w = g["g_pmf"]
    w = (w-w.mean())/w.std()
    ids = {k:int(np.argmax((g[k]-null)/sd)) for k in ("g_tail","opt_tail")}
    return ids,w


def ratio(a,b):
    return float(a/b) if b>0 else None


def gain_bar(g,ids,w):
    null = 1.-BETA
    sd = np.sqrt(null*BETA)
    standard,opt = [(g[k]-null)/sd for k in ("g_tail","opt_tail")]
    j = ids["opt_tail"]
    base = g["discrete"]
    learned = g["g_pmf"] @ w
    gain = g["opt_tail"]-g["g_tail"]
    gn = np.sqrt(max(0.,32.*np.sum(g["g_pmf"]**2)-1.))
    upper = np.sqrt(max(0.,32.*np.sum(g["envelope"]**2)-1.))
    assert np.allclose(g["g_pmf"].sum(),1.) and np.allclose(g["envelope"].sum(),1.)
    assert min(g["g_pmf"].min(),g["envelope"].min())>-1.e-10
    assert upper>=gn-1.e-8 and gn>=learned-1.e-8 and gn>=base-1.e-8
    return dict(n=float(g["n"]),mean_max=float(g["a"]),
                continuous=float(g["continuous"]),continuous_extra=float(g["continuous_extra"]),
                continuous_relative=ratio(g["continuous_extra"],g["continuous"]),
                discrete=float(base),discrete_extra=float(g["discrete_extra"]),
                discrete_relative=ratio(g["discrete_extra"],base),
                g_tail=float(standard[ids["g_tail"]]),g_tail_at_opt=float(standard[j]),
                opt_tail=float(opt[j]),opt_best_on_test=float(opt.max()),
                opt_tail_gain=float(opt[j]-base),
                max_tail_raw_gap=float(gain.max()),max_tail_gap_beta=float(BETA[gain.argmax()]),
                learned=float(learned),learned_gain=float(learned-base),
                g_oracle=float(gn),all_oracle_upper=float(upper),
                oracle_relative=ratio(upper-base,base))


def report(data,ids,w):
    g = mean_batch(data)
    marks = len(data["a"])
    group = dict(total=data["total"],events=marks,rate=marks/data["total"],
                 metrics=gain_bar(g,ids,w),peaked={},
                 g_pmf=g["g_pmf"].tolist(),envelope=g["envelope"].tolist(),
                 g_tail=g["g_tail"].tolist(),opt_tail=g["opt_tail"].tolist())
    for level in (.95,.99):
        mask = data["a"]>=level
        subset = {k:x[mask] for k,x in data.items() if k!="total"}
        summary = gain_bar(mean_batch(subset),ids,w) if mask.any() else None
        group["peaked"][level] = dict(events=int(mask.sum()),rate=float(mask.mean()),metrics=summary)
    return group


def gates(rows):
    g = list(rows.values())
    fields = ("discrete","learned","opt_tail","g_oracle","all_oracle_upper")
    avg = {k:float(np.mean([x["metrics"][k] for x in g])) for k in fields}
    def passed(k):
        return (avg[k]>=1.1*avg["discrete"] and avg[k]>=avg["discrete"]+.05
                and all(x["metrics"][k]>=x["metrics"]["discrete"]-.03 for x in g))
    drop = all(x["metrics"]["discrete_relative"]<.05
               and x["metrics"]["continuous_extra"]<.03 for x in g)
    return dict(mean=avg,threshold=passed("opt_tail"),table=passed("learned"),drop_same_score=drop)


def run(tokenizer,trace_dir,extended):
    sets,checks = inputs(tokenizer,trace_dir,extended)
    local = json.loads((FOLDER.parent/"walsh_clock/local.json").read_text())
    assert local["sha256"]==checks and tuple(k for k,_ in sets)==GROUPS
    classes = LocalClasses(Tokenizer.from_file(str(tokenizer)))
    data = {"train":{},"test":{}}
    counts = {}
    for j,(group,material) in enumerate(sets):
        observed = [trace(classes,j,material,repeat) for repeat in range(16)]
        expected = local["by_bits"]["8"][group]["lengths"]["320"]["means"]["issued"]
        actual = sum(x is not None for sample in observed for x in sample[:320])/16
        assert expected==actual
        counts[group] = actual
        for split,samples in (("train",observed[:4]),("test",observed[4:])):
            stats = rows([x for s in samples for x in s])
            data[split][group]=stats
            print(group,split,len(stats["n"]),stats["total"],flush=True)
    ids,w = choose(list(data["train"].values()))
    reports = {split:{name:report(vals,ids,w) for name,vals in groups.items()}
               for split,groups in data.items()}
    for name,row in reports["test"].items():
        print(name,row["metrics"],flush=True)
    decision = gates(reports["test"])
    print(decision)
    result = dict(sha256=checks,seed=SEED,matched_issued_320=counts,split="0:4 vs 4:16",
                  beta={k:float(BETA[i]) for k,i in ids.items()},learned_weights=w.tolist(),
                  reports=reports,gates=decision)
    (FOLDER/"trajectory.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer","trace_dir","extended"):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
