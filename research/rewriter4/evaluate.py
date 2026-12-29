"""Reconcile untuned editor outputs with the assigned messages and original facts."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import statistics

from wassermark.wordcode import words
from wassermark.paired_examples import MODES, read, facts_from
from wassermark.combined import CombinedReader, CombinedKey
from wassermark.prose_generate import vocabulary
from research.paired_examples.evaluate import actual
from .tasks import HERE, PROMPTS, cases, rows

ALPHAS=(.001,.01)


def validate(root, expected, config):
    run=json.loads((root/"run.json").read_bytes())
    spec=json.loads((HERE/"source.json").read_bytes())
    assert run['revision']==spec['revision'] and run['model']==spec['repo']
    pack=json.loads(config.read_bytes())
    digest=pack['args'][-1]
    packet=config.with_name(config.stem+"_input.jsonl").read_bytes()
    assert [json.loads(row) for row in packet.splitlines()]==expected
    assert hashlib.sha256(packet).hexdigest()==run["data"]==digest
    data=[json.loads(line) for line in (root/"outputs.jsonl").read_bytes().splitlines()]
    assert len(data)==run["n"]==len(expected)
    by_id={row['id']:row for row in data}
    assert sorted(by_id)==[r["id"] for r in expected]
    assert all(by_id[r["id"]]["limit"]==r["limit"] for r in expected)
    return run,by_id


def outcome(case,r):
    if case["bits"] is None:
        return "false" if r.detected else "clear"
    if not r.detected:
        return "refusal"
    if (r.bits,r.value)==(case["bits"],case["value"]):
        return "correct"
    return "wrong"


def detail(rid,case,kind,row,reader):
    text=row["text"]
    orig=case["text"]
    expected=actual(case["domain"],case["pair"])
    observed=Counter(facts_from(text))
    missing=expected-observed
    def trigrams(txt):
        ws=words(txt)
        return set(zip(ws,ws[1:],ws[2:]))
    common=trigrams(text)&trigrams(orig)
    tests={}
    combined=reader.evaluate(text)
    for a in ALPHAS:
        for method in MODES:
            r=read(text,reader.examples,method=method,alpha=a)
            tests[f"{method}/{a}"]=outcome(case,r)
        tests[f"R5/{a}"]=outcome(case,combined.decide(a))
    return dict(id=rid,kind=kind,seed=case["seed"],domain=case["domain"],bits=case["bits"],
                capped=row["capped"],words=len(words(text)),orig_words=len(words(orig)),
                identical=words(text)==words(orig),covered=len(common)/len(trigrams(orig)),
                missing=sum(missing.values()),extra=sum((observed-expected).values()),
                fields=[str(x) for x in missing.elements()],tests=tests)


def subset(data,kind,bits):
    return [d for d in data if d["kind"]==kind and d["bits"]==bits]


def summary(data):
    groups=[]
    for kind,bits in product(PROMPTS,[None,0,8,16]):
        block=subset(data,kind,bits)
        tests={name:dict(Counter(d["tests"][name] for d in block)) for name in block[0]["tests"]}
        values=dict(n=len(block),kind=kind,bits=bits,cap=sum(d['capped'] for d in block),
                    exact=sum(d['missing']==0 for d in block),
                    exact_no_extra=sum(d['missing']==d['extra']==0 for d in block),
                    identical=sum(d['identical'] for d in block),
                    missing=dict(Counter(d['missing'] for d in block)),
                    median_overlap=statistics.median(d['covered'] for d in block),
                    length_ratio=sum(d['words'] for d in block)/sum(d['orig_words'] for d in block),
                    tests=tests)
        print(kind,bits,values['exact'],values["cap"],"S16",tests["S16/0.001"],
              *[tests[m+"/0.001"].get("correct",0) for m in ("Full","Inputs","R5")])
        groups.append(values)
    return groups


def contrasts(data):
    contrasts=[]
    for kind,other in product(("paraphrase","translate"),("Full","Inputs")):
        vals=Counter()
        for d in subset(data,kind,16):
            vals[d["seed"]]+=int(d["tests"]["S16/0.001"]=="correct")-int(d["tests"][other+"/0.001"]=="correct")
        assert len(vals)==12
        obs=sum(vals.values())
        num=sum(abs(sum(s*v for s,v in zip(signs,vals.values(),strict=True)))>=abs(obs)
                for signs in product((-1,1),repeat=len(vals)))
        p=num/2**len(vals)
        contrasts.append(dict(kind=kind,other=other,deltas=dict(vals),sum=obs,p=p,
                              adjusted=min(1.,p*4)))
    return contrasts


def evaluate(root,tok,out):
    info,edited=validate(root,rows(),HERE/"gpu.json")
    data=[]
    for i,case in enumerate(cases()):
        if i%12==0:
            reader=CombinedReader(tok,CombinedKey.demo(case["seed"]))
        for j,kind in enumerate(PROMPTS):
            rid=i*len(PROMPTS)+j
            data.append(detail(rid,case,kind,edited[rid],reader))
    report=dict(summary=summary(data),contrasts=contrasts(data),details=data)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","tok","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    evaluate(a.root,vocabulary(a.tok),a.out)
