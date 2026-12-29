"""Independent rational certificate verification by explicit enumeration and flow.

No projection, dynamic program or S30e selector is imported. The transport uses
integer capacities, multiplying distributions by a common denominator.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import json
from math import lcm
from pathlib import Path
from statistics import mean
import time

import networkx as nx
import numpy as np

from wassermark import grammar_structure as st, grammar_verb as gv

HERE=Path(__file__).parent


def raw_book(i):
    seed=953001+i
    data=np.random.default_rng([953003,i]).bytes(2)
    detector=gv.Exercise(gv.Key.demo(seed),mode="diverse")
    scores=[st.merit(detector.word(gv.ge.message(data),t)) for t in range(39)]
    offers=Counter()
    for offer in combinations(range(39),3):
        if len({x%13 for x in offer})==3:
            eligible=tuple(x for x in offer if scores[x] is not None)
            offers[eligible]+=1
    assert sum(offers.values())==7722
    offers.pop((),None)
    return scores,offers


def assignment(offer_weights,probabilities):
    """Integer feasibility test, using every distinct successful subset."""
    a=sum(offer_weights.values())
    denominator=lcm(a,*(p.denominator for p in probabilities))
    network=nx.DiGraph()
    for i,p in enumerate(probabilities):
        if p:
            network.add_edge(i,"sink",capacity=int(denominator*p))
    for eligible,count in offer_weights.items():
        amount=denominator//a*count
        network.add_edge("start",eligible,capacity=amount)
        for i in eligible:
            network.add_edge(eligible,i,capacity=amount)
    achieved,flow=nx.maximum_flow(network,"start","sink",
                                  flow_func=nx.algorithms.flow.preflow_push)
    assert achieved==denominator
    columns=[0]*len(probabilities)
    for eligible,count in offer_weights.items():
        row=flow[eligible]
        assert sum(row.values())==denominator//a*count
        for i,z in row.items():
            assert z>=0 and i in eligible
            columns[i]+=z
    assert all(c==denominator*p for c,p in zip(columns,probabilities,strict=True))
    return denominator.bit_length()


def direct(probs,lam,scores,offers,*,unrestricted=False,check_flow=False):
    """Return exact score, collision, dual gap, and flow size."""
    u=tuple(map(F,probs))
    assert min(u)>=0 and sum(u)==1 and len(u)==39
    assert not any(u[i] for i,s in enumerate(scores) if s is None)
    value=sum(x*(s or 0) for x,s in zip(u,scores,strict=True))
    collision=sum(p*p for p in u)
    q=[x-lam*(s or 0) for x,s in zip(u,scores,strict=True)]
    scale=lcm(*(x.denominator for x in q))
    cost=[int(z*scale) for z in q]
    if unrestricted:
        lower=F(min(c for c,s in zip(cost,scores,strict=True) if s is not None),scale)
    else:
        weighted=sum(n*min(cost[i] for i in v) for v,n in offers.items())
        lower=F(weighted,scale*sum(offers.values()))
    size=assignment(offers,u) if check_flow else 0
    return value,collision,collision-lam*value-lower,size


def verify(record,books,**kwargs):
    lam=F(record["lam"])
    goal=F(record["target"])
    assert lam>=0
    values=[direct(p,lam,*book,**kwargs)
            for p,book in zip(record["distributions"],books,strict=True)]
    merit=mean(v[0] for v in values)
    cost=mean(v[1] for v in values)
    assert all(not z[2] for z in values)
    assert merit==F(record["merit"]) and cost==F(record["collision"])
    assert merit>=goal and lam*(merit-goal)==0
    return max(v[-1] for v in values)


def baseline(books):
    best_law=[]
    for scores,offers in books:
        p=[F()]*len(scores)
        a=sum(offers.values())
        for s,n in offers.items():
            top=max(scores[i] for i in s)
            ties=[i for i in s if scores[i]==top]
            for i in ties:
                p[i]+=F(n,len(ties)*a)
        best_law.append(p)
    return best_law


def run(primary=False):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    report=json.loads((HERE/"frontier.json").read_bytes())
    seeds=[953001+i for i in range(2,48,3)]
    assert seeds==report["seeds"]
    books=[raw_book(seed-953001) for seed in seeds]
    best=baseline(books)
    baseline_risk=mean(sum(z*z for z in p) for p in best)
    maximum=mean(sum(x*(s or 0) for s,x in zip(scores,p,strict=True))
                 for (scores,_),p in zip(books,best,strict=True))
    assert maximum==F(report["maximum_score"]) and baseline_risk==F(report["best_rule"])
    assert F(report["cutoff"])==baseline_risk*F(4,5)
    assert report["possible"]==(F(report["frontier"]["2"]["collision"])<=F(report["cutoff"]))
    for label,record in report["frontier"].items():
        if label!="free_score":
            assert F(record["target"])==maximum-int(label)
        print("loss",label,"flow bits",verify(record,books,check_flow=(not primary or label=="2")))
    assert F(report["unconstrained"]["target"])==maximum-2
    verify(report["unconstrained"],books,unrestricted=True)
    for item,book,p in zip(report["individual"],books,best,strict=True):
        assert F(item["target"])==sum(x*(s or 0) for s,x in zip(book[0],p,strict=True))-2
        verify(item,[book],check_flow=not primary)
    assert F(report["individual_mean"])==mean(F(r["collision"]) for r in report["individual"])
    # Direct Hilbert-space relaxation. No nonnegativity or offer constraint.
    norms=[]
    centers=[]
    sizes=[]
    for scores,_ in books:
        labels=[s for s in scores if s is not None]
        center=F(sum(labels),len(labels))
        centers.append(center)
        sizes.append(F(1,len(labels)))
        norms.append(sum((s-center)**2 for s in labels))
    need=max(F(),maximum-2-mean(centers))
    relaxation=mean(sizes)+need**2/mean(norms)
    print("Cauchy",relaxation,float(relaxation))
    assert relaxation<=F(report["unconstrained"]["collision"])
    print("rational certificates checked",len(books),"books",sum(sum(o.values()) for _,o in books),
          "successful offers",nx.__version__)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-only",action="store_true",help="limit flow checks to 2-point loss")
    begin=time.process_time()
    run(parser.parse_args().primary_only)
    print("CPU",time.process_time()-begin)
