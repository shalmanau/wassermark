"""S19 structural pilot. No translation or paraphrase data enter this run."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import json
from math import factorial
import re
import time

import numpy as np

from wassermark.relation_payload import RelationGame, count, edges, extract, render, WIDTH
from .tasks import HERE, cases, KEYS


def verdict(hit,data):
    if not hit.detected:
        return "refused"
    return "correct" if hit.data==data else "wrong"


def summary(records):
    return {name:{k:counts[k] for k in ("correct","refused","wrong")}
            for name,counts in records.items()}


def age(a):
    return dict(median_ms=float(np.median(a)),p95_ms=float(np.quantile(a,.95)))


def screen():
    cohort = cases()
    grades = json.loads((HERE/"blind.json").read_text())
    ids = list(map(int,np.random.default_rng(619239).permutation((0,5,6,11))))
    audit = {k:int(sum(r[k] for r in grades)) for k in ("coherent","consistent","natural","leak")}
    audit["solved"] = sum(tuple(r["answer"])==cohort[i]["solution"]
                          for i,r in zip(ids,grades,strict=True))
    audit["ids"] = ids
    protocols = {}
    for n in WIDTH:
        timing,words = [],[]
        records = defaultdict(Counter)
        volumes = defaultdict(Counter)
        episodes = [item for item in cohort if item["animals"]==n]
        for episode in episodes:
            game = RelationGame(episode["seed"])
            data = episode["data"]
            text = episode["text"]
            graph = episode["graph"]
            word = game.assignment(data,animals=n)
            words.append(len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?",text)))
            for _ in range(32):
                start = time.process_time_ns()
                got = game.decode(text)
                timing.append((time.process_time_ns()-start)/1.e6)
                assert got.detected and got.data==data

            def trial(name,obs,*,soft=False,required=True,alpha=.001):
                if isinstance(obs,str):
                    h = game.decode(obs,soft=soft,alpha=alpha)
                else:
                    h = game.decode_edges(obs,animals=n,soft=soft,alpha=alpha)
                state = verdict(h,data)
                if required:
                    assert state=="correct", (episode["id"],name,h)
                records[name][state] += 1
                volumes[name][h.volume] += 1

            trial("original",text)
            sentences = re.split(r"(?<=[.!?])\s+",text)
            rng = np.random.default_rng([619241,episode["id"]])
            trial("shuffle"," ".join(rng.permutation(sentences)))
            trial("retype"," ".join(s.lower() for s in sentences))
            for k in (1,2):
                for part in combinations(range(len(sentences)),k):
                    trial(f"missing_sentences_{k}",
                          " ".join(v for i,v in enumerate(sentences) if i not in part))
                for part in combinations(range(n),k):
                    trial(f"missing_animals_{k}",
                          tuple(frozenset((i,j) for i,j in col if i not in part) for col in graph))
            for j,col in enumerate(word):
                for i,correct in enumerate(col):
                    for other in range(n):
                        if other==correct:
                            continue
                        sub = list(graph)
                        sub[j] = sub[j]^{(i,correct),(i,other)}
                        trial("substitution",sub)
                # Change two semantic labels, preserving the full set of entities.
                trial_word = list(word)
                trial_word[j] = (col[1],col[0],*col[2:])
                e = edges(trial_word)
                trial("swap",e,required=False)
                trial("swap_soft",e,soft=True,required=False)
                trial("swap_soft_1pct",e,soft=True,required=False,alpha=.01)
            for i in range(n):
                e = [col^{((i+j)%n,seq[(i+j)%n]),((i+j)%n,seq[(i+j+1)%n])}
                     for j,(col,seq) in enumerate(zip(graph,word,strict=True))]
                trial("independent_substitutions",e)
                e = [frozenset((a,b) for a,b in col if a not in {(i+j)%n,(i+j+1)%n})
                     for j,col in enumerate(graph)]
                trial("independent_erasures",e)
                e = [col|{((i+j)%n,seq[(i+j+1)%n]),((i+j)%n,seq[(i+j+2)%n])}
                     for j,(col,seq) in enumerate(zip(graph,word,strict=True))]
                trial("independent_insertions",e)
            missing = tuple(frozenset((i,j) for i,j in col if i>=3) for col in graph)
            trial("missing_animals_3",missing,required=False)
            trial("missing_animals_3_soft",missing,soft=True,required=False)

        d = len(episodes[0]["graph"])
        space = factorial(n)**d
        L = count(n)
        c = 2**d
        no_other = float(np.prod([1-(L-1)/(space-1-i) for i in range(c-1)]))
        protocols[n] = dict(trials=summary(records),costs=volumes,timing=age(timing),words=words,
                            space=space,labels=L,raw_price=L/space,max_price=L*c/space,
                            random_code_no_tie=no_other)
        print(n,protocols[n]["timing"],protocols[n]["trials"],flush=True)
    return dict(blind=audit,by_profile=protocols)


def negative(n,seed,trials):
    from scipy.stats import binomtest
    rng = np.random.default_rng([619243,n,seed])
    decoder = RelationGame(seed)
    d = 3 if n==8 else 4
    hits = np.zeros(2,dtype=int)
    for trial in range(trials):
        plain = tuple(tuple(map(int,rng.permutation(n))) for _ in range(d))
        full = edges(plain)
        erased = tuple(frozenset((i,k) for i,k in col if i>=2) for col in full)
        if trial < 20:
            text = render(plain)
            assert extract(text)==(n,full)
            assert decoder.decode(text)==decoder.decode_edges(full,animals=n)
        hits[0] += decoder.decode_edges(full,animals=n).detected
        hits[1] += decoder.decode_edges(erased,animals=n).detected
    out = {}
    for name,value,volume in zip(("full","two_erased"),hits,(1,2**d),strict=True):
        exact = count(n)*volume/factorial(n)**d
        interval = binomtest(int(value),trials).proportion_ci()
        p = binomtest(int(value),trials,.001,alternative="greater").pvalue
        out[name] = dict(fp=int(value),n=trials,exact=exact,ci95=list(interval),above_001=p)
    return out


if __name__=="__main__":
    result = screen()
    result["null"] = {}
    for n in WIDTH:
        reports = {}
        for seed in KEYS:
            reports[seed] = negative(n,seed,20000)
            print(n,seed,[v["fp"] for v in reports[seed].values()],flush=True)
        result["null"][n] = reports
    (HERE/"screen.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
