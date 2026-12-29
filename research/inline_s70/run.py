"""One fixed research run. Public data only, no service, credentials or network."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time

from research.phrase_s65.c_check import corrected
from research.phrase_s65.c_run import inputs, donors, available
from research.phrase_s65.engine import (LIMIT, R, RAW, mass, ranks, read, shift,
                                        suffix, targets, trial)
from research.phrase_s65.patches import sentences
from research.phrase_s65.transfer import train
from research.prose_model.m5 import filter_groups
from research.prose_model.neutral import tighten
from research.prose_model.priced import cardinality
from research.prose_model.syntax import distance
from wassermark.wordcode import words

from .cube import MODES, cube, document
from .resources import Resources


HERE = Path(__file__).parent
KEYS = (2083,2087,2089)
PROFILES = ("one","tenth","bytes","agreed")


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")


def stress_witness(groups,budget,cap):
    """Most expensive realized path in edited words. Minimize style price for ties."""
    dp = {0:(0,())}
    for group in groups:
        nxt = {}
        for d,(price,path) in dp.items():
            for j,opt in enumerate(group):
                cost = d+opt["cost"]
                p = price+opt["price"]
                if cost>budget or p>cap:
                    continue
                tag = p,path+(j,)
                if cost not in nxt or tag<nxt[cost]:
                    nxt[cost]=tag
        dp=nxt
    d = max(dp)
    return d,dp[d][1]


def baselines(resources,text,n):
    groups,_ = filter_groups(resources.editor,resources.editor.sets(text)["N"],resources.law)
    m6,_ = tighten(resources.editor,groups)
    result = {}
    for mode,cases,budget,cap in (("M5",groups,n//4,15*n),("M6",m6,n//8,10*n)):
        lo,hi = [cardinality(cases,budget,cap,flag) for flag in (True,False)]
        cost,path = stress_witness(cases,budget,cap)
        value = " ".join(opts[j]["text"] for opts,j in zip(cases,path,strict=True))
        result[mode] = {
            "lower":lo,"upper":hi,"unpriced":cardinality(cases,n//4,None,False),
            "stress":value,"stress_changes":cost,"path":list(path),
        }
        assert 1<=lo<=hi<=result[mode]["unpriced"]
    return result


def technical(rows,budget):
    ways = suffix(rows,budget)
    hashes = ranks(rows,ways,LIMIT)
    total = sum(ways[0])
    out = {"widths":list(map(len,rows)), "formal":total,"examined":len(hashes)}
    for profile in PROFILES:
        target = targets(profile)
        exact = mass(hashes,target)
        unknown = (total-len(hashes))*sum(b-a for a,b in target)
        trials = []
        for seed in KEYS:
            entry = trial(rows,ways,hashes,seed,profile,emit=True)
            selected = entry.get("text")
            if selected:
                assert read(" ".join(selected.upper().split()),shift(seed),profile)==(16,RAW)
            trials.append(entry)
        out[profile] = {"mass":exact,"unbounded_upper":min(R,exact+unknown),"trials":trials}
    return out


def diagnostics(resources,i,text,rules):
    n = len(words(text))
    parts,local,initial = document(resources,text,rules)
    record = {"id":i,"words":n,"initial":initial}
    timings = {}
    start = time.process_time()
    for mode in MODES:
        rows,log,union = cube(local,parts,n//4,mode)
        log["channel"] = technical(rows,n//4)
        assert log["channel"]["formal"]==2**log["slots"]
        record[mode] = log
        if mode=="P":
            record["family"] = {"channel":technical(union,n//4)}
        timings[mode] = round(time.process_time()-start,3)
        start = time.process_time()
    rows,dropped,edits = available(text,rules)
    groups = [[{"cost":v.edits,"price":0} for v in group] for group in rows]
    cost,path = stress_witness(groups,n//4,0)
    value = "".join(group[j].text for group,j in zip(rows,path,strict=True))
    record["T"] = {"channel":technical(rows,n//4),"stress":value,"stress_changes":cost,
                   "path":list(path),"candidates":sum(map(len,edits)),"removed":dropped}
    record.update(baselines(resources,text,n))
    for mode in (*MODES,"M5","M6","T"):
        output = record[mode]
        assert output["stress_changes"]>=distance(words(text),words(output["stress"]))
        assert len(sentences(output["stress"]))==len(parts)
    timings["controls"] = round(time.process_time()-start,3)
    print(i,"cpu",timings,"rssKiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          "slots",[record[m]["slots"] for m in MODES],
          "versions",[record[m]["channel"]["formal"] for m in (*MODES,"family","T")],
          "m5/6",[record[m]["upper"] for m in ("M5","M6")],flush=True)
    return record


def run(cli):
    start = time.process_time()
    docs = list(inputs())
    if cli.development:
        sources = [(i,t) for i,t,_,_ in docs]
    else:
        raw = json.loads((HERE/"source.json").read_text())
        sources = [(d["id"],d["text"]) for d in raw]
        assert [i for i,_ in sources]==list(range(1,7))
    resources = Resources(cli.data,cli.udpipe,cli.law)
    print("load_cpu",time.process_time()-start,flush=True)
    result = []
    with corrected():
        for i,text in sources:
            rules = train(donors(i if cli.development else None,docs))
            result.append(diagnostics(resources,i,text,rules))
            resources.clear()
    save(cli.output,result)
    print("total_cpu",time.process_time()-start,"rssKiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for name in ("data","udpipe","law","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--development",action="store_true")
    run(cli.parse_args())
