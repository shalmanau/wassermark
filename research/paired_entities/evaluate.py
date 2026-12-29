"""Audit the sealed S17-E packet, including all controls and refusals."""
from collections import Counter
import argparse
from itertools import product
import json
from pathlib import Path
import statistics
import time
from scipy.stats import binomtest

from wassermark.joint_reader import JointKey, JointReader
from wassermark.prose_generate import vocabulary
from wassermark import entities as e
from wassermark.wordcode import words
from research.rewriter4.evaluate import validate, outcome
from .edits import HERE, INSTR, rows, cases


def score(payload,kind,edited,reader,full):
    text=edited['text']
    start=time.process_time_ns()
    hit=reader.entities.detect(text,alpha=.01)
    cpu=(time.process_time_ns()-start)/1.e6
    base=full.detect(text,alpha=.01)
    all_scores=reader.evaluate(text)
    facts=e.extract(text)
    original=tuple(map(frozenset,zip(*payload['events'],strict=True)))
    missing=[len(x-y) for x,y in zip(original,facts,strict=True)]
    extra=[len(y-x) for x,y in zip(original,facts,strict=True)]
    tests={}
    marked=payload["bits"] is not None
    for a in (.001,.01):
        for name,trial in (("RS",hit),("Full",base),("R6",all_scores.decide(a))):
            tests[f"{name}/{a}"]=outcome(payload,trial) if trial.p<=a else ("refusal" if marked else "clear")
    return dict(id=edited['id'],seed=payload['seed'],kind=kind,topic=payload['topic'],bits=payload["bits"],
                cpu_ms=cpu,missing=missing,extra=extra,matched=sum(2-v for v in missing),
                capped=edited["capped"],identical=words(text)==words(payload["text"]),
                old_words=len(words(payload['text'])),words=len(words(text)),tests=tests)


def subset(data,kind,bits):
    return [d for d in data if d["kind"]==kind and d["bits"]==bits]


def summary(data):
    groups=[]
    for kind,bits in product(INSTR,[None,0,8,16]):
        block=subset(data,kind,bits)
        tests={n:dict(Counter(d["tests"][n] for d in block)) for n in block[0]["tests"]}
        count=lambda r:tests[r].get('correct',0)
        exact=count("RS/0.001")
        flags=[d for d in block if d['matched']==6 and sum(d['extra'])==0]
        record=dict(n=len(block),kind=kind,bits=bits,cap=sum(d['capped'] for d in block),
                    exact_inventory=len(flags),identical=sum(d['identical'] for d in block),
                    missing_by_type=[sum(d["missing"][j] for d in block) for j in range(3)],
                    extra_by_type=[sum(d["extra"][j] for d in block) for j in range(3)],
                    matched=dict(Counter(d['matched'] for d in block)),
                    median_ms=statistics.median(d['cpu_ms'] for d in block),
                    ratio=sum(d['words'] for d in block)/sum(d['old_words'] for d in block),
                    tests=tests)
        if bits is not None:
            record["ci"]=list(binomtest(exact,len(block)).proportion_ci())
        print(kind,bits,record["exact_inventory"],tests["RS/0.001"],count("Full/0.001"),count("R6/0.001"))
        groups.append(record)
    return groups


def contrasts(data):
    pairs=[]
    for kind in ("rewrite","translate","redact"):
        block=subset(data,kind,16)
        counts=Counter()
        for d in block:
            counts["".join(str(int(d['tests'][method+"/0.001"]=="correct")) for method in ("RS","Full"))]+=1
        n=counts["10"]+counts["01"]
        p=binomtest(counts["10"],n).pvalue if n else 1.
        pairs.append(dict(kind=kind,table=dict(counts),p=p,adjusted=min(1.,3*p)))
    return pairs


def evaluate(root,tok,out):
    info,edited=validate(root,rows(),HERE/"edits.json")
    data=[]
    for i,case in enumerate(cases()):
        k=JointKey.demo(case["seed"])
        if i%4==0:
            reader=JointReader(tok,k)
            full=e.Reader(k.entities,method="Full")
        assert reader.entities.key==k.entities
        for j,kind in enumerate(INSTR):
            rid=i*len(INSTR)+j
            data.append(score(case,kind,edited[rid],reader,full))
    report=dict(summary=summary(data),contrasts=contrasts(data),details=data)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","tok","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    evaluate(a.root,vocabulary(a.tok),a.out)
