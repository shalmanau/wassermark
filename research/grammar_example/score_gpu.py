"""S30-G. Full-answer scoring after independent blind judgments are frozen."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re
from time import process_time_ns

import numpy as np
from scipy.stats import binomtest

from wassermark import grammar_verb as gv

from . import blind,structure
from .evaluate import ci, verdict
from .pilot import fixed_file
from .workload import ARMS, HERE, MODELS, TASKS, data, reader, row, sentence


def key(r):
    return r["source"],r["model"],r["arm"]


def normalized(text):
    return gv.ge._WORD.findall(gv.normalized(text))


def details(answer,mt,grade,detector):
    i,family,arm=key(answer)
    assert key(mt)==key(answer)
    expected=row(i,arm)
    target=data(i)
    marked=arm!="plain"
    text=answer["text"]
    parsed=gv.extract(text)
    tokens=normalized(text)
    action=sentence(i,arm)
    original=normalized(action) if action else []
    ds=dict(source=i,model=family,arm=arm,bits=8*len(target or b""),
            grade=grade,strict=grade=="1111",words=len(tokens),
            prefix=bool(original) and tokens[:len(original)]==original,
            all_roles=bool(expected) and all(x in s for s,x in zip(parsed,expected,strict=True)),
            shape=list(map(len,parsed)),mt_shape=list(map(len,gv.extract(mt["text"]))),
            mt_capped=mt["capped"],issued=bool(expected))
    old=gv.ge.Exercise(detector.key.original)
    for name,value in (("primary",text),("translated",mt["text"])):
        code=detector.detect(value)
        ds[name+"_p"]=code.p
        for suffix,hit in (("",code),("_1pct",detector.detect(value,alpha=.01)),
                           ("_six",old.detect(value))):
            state=verdict(hit,target,marked)
            if name=="translated" and mt["capped"] and marked and state=="correct":
                state="capped"
            if expected is None and marked:
                state="unavailable"
            ds[name+suffix]=state
        if ds[name] in ("wrong","false_positive"):
            ds[name+"_returned"]=None if code.data is None else code.data.hex()
    ds["joint"]=(ds["strict"] and ds["primary"]=="correct") if marked else None
    ds["joint_mt"]=(ds["joint"] and ds["translated"]=="correct") if marked else None
    return ds


def summarize(rows,raw):
    n=len(rows)
    assert n==len(raw) and all(key(r)==key(t) for r,t in zip(rows,raw,strict=True))
    out=dict(n=n,strict=sum(r["strict"] for r in rows),
             criteria=[sum(int(r["grade"][j]) for r in rows) for j in range(4)],
             prefix=sum(r["prefix"] for r in rows),all_roles=sum(r["all_roles"] for r in rows),
             capped=sum(r["capped"] for r in raw),mt_capped=sum(r["mt_capped"] for r in rows))
    for k in ("primary","translated"):
        for suffix in ("","_1pct","_six"):
            out[k+suffix]=dict(Counter(r[k+suffix] for r in rows))
    if rows[0]["arm"]!="plain":
        for k in ("joint","joint_mt"):
            out[k]=sum(r[k] for r in rows)
            out[k+"_ci"]=ci(out[k],n)
        for k in ("primary","translated"):
            out[k+"_ci"]=ci(out[k].get("correct",0),n)
    else:
        out["fp_ci"]=ci(out["primary"].get("false_positive",0),n)
    out["quality_ci"]=ci(out["strict"],n)
    out["avg_words"]=sum(r["words"] for r in rows)/n
    for k in ("seconds","sampler","tokens","prompt_tokens","forwards"):
        out["avg_"+k]=sum(r[k] for r in raw)/n
    out["tokens_per_s"]=out["avg_tokens"]/out["avg_seconds"]
    return out


def evaluate(answers,mt,grades):
    labels={(int(i),m,a):g for i,marks in grades.items()
            for (m,a),g in zip(blind.permutation(int(i)),marks,strict=True)}
    raw={key(r):r for r in answers}
    trans={key(r):r for r in mt}
    required={(i,m,a) for i in range(len(TASKS)) for m in MODELS for a in ARMS}
    if not (set(raw)==set(labels)==set(trans)==required and len(raw)==len(answers)==len(mt)):
        raise ValueError("Omitted or duplicated output")
    if not all(re.fullmatch(r"[01]{4}",g) for g in labels.values()):
        raise ValueError("Malformed grade")
    detectors={i:reader(i) for i in range(len(TASKS))}
    scores={k:details(r,trans[k],labels[k],detectors[k[0]]) for k,r in raw.items()}
    models={}
    for m in MODELS:
        table,groups={},{}
        for a in ARMS:
            keys=[(i,m,a) for i in range(len(TASKS))]
            table[a]=summarize([scores[k] for k in keys],[raw[k] for k in keys])
            groups[a]={}
            for bits in (0,8,16):
                subset=[k for k in keys if scores[k]["bits"]==bits]
                groups[a][str(bits)]=summarize([scores[k] for k in subset],[raw[k] for k in subset])
        x,y=table["example"],table["plain"]
        checks=dict(joint=x["joint"]>=9,
                    original=x["primary"].get("correct",0)>=10,
                    translated=x["translated"].get("correct",0)>=8,
                    subgroups=min(s["joint"] for s in groups["example"].values())>=2,
                    quality=x["strict"]>=y["strict"]-2,
                    no_wrong=not (x["primary"].get("wrong",0) or x["translated"].get("wrong",0)))
        pairs=[(scores[i,m,"example"]["joint"],scores[i,m,"concepts"]["joint"])
               for i in range(len(TASKS))]
        gain=sum(a and not b for a,b in pairs)
        loss=sum(b and not a for a,b in pairs)
        p=float(binomtest(gain,gain+loss,p=.5,alternative="two-sided").pvalue) if gain+loss else 1.
        comparison=dict(example_only=gain,concepts_only=loss,p=p,bonferroni=min(1.,2*p))
        models[m]=dict(table=table,by_bits=groups,comparison=comparison,
                       checks=checks,passed=all(checks.values()))
    return dict(passed=all(r["passed"] for r in models.values()),models=models,
                outputs=list(scores.values()))


def timing(answers,repeats=21):
    detectors=[reader(i) for i in range(len(TASKS))]
    by_model={m:[] for m in MODELS}
    for r in answers:
        run=detectors[r["source"]].detect
        run(r["text"])
        observations=[]
        for _ in range(repeats):
            start=process_time_ns()
            run(r["text"])
            observations.append((process_time_ns()-start)/1e6)
        by_model[r["model"]].append(float(np.median(observations)))
    for m,v in by_model.items():
        print(m,"read median ms",np.median(v),"p95",np.quantile(v,.95))
    for a in ARMS:
        observations=[]
        for i in range(len(TASKS)):
            rng=np.random.default_rng([931043,i])
            d=detectors[i]
            target=data(i)
            durations=[]
            for _ in range(repeats):
                start=process_time_ns()
                if a=="plain":
                    choices=tuple(zip(*(rng.permutation(n)[:3].tolist() for n in gv.CAPACITY),
                                      strict=True))
                else:
                    choices=d.proposals(target,rng=rng)
                selected=structure.best(choices)
                if selected:
                    if a=="concepts":
                        _=tuple(v["en"] for v in gv.ge.concepts(selected[:-1]))+(
                            gv.ACTIONS[selected[-1]][0],)
                    else:
                        _=structure.render(selected,"en",i//3%3)
                durations.append((process_time_ns()-start)/1e6)
            observations.append(float(np.median(durations)))
        print(a,"composition median ms",np.median(observations),"p95",np.quantile(observations,.95))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timing",action="store_true")
    args=p.parse_args()
    answers=json.loads((HERE/"gpu_answers.json").read_bytes())
    mt=json.loads((HERE/"gpu_translations.json").read_bytes())
    ratings=json.loads((HERE/"gpu_ratings.json").read_bytes())
    summary=evaluate(answers,mt,ratings)
    fixed_file(HERE/"gpu_scores.json",summary)
    print("Pass",summary["passed"])
    for m,r in summary["models"].items():
        print(m,r["checks"],r["comparison"])
        for a,s in r["table"].items():
            print(m,a,s["criteria"],s["strict"],s["prefix"],s["primary"],s["translated"],
                  s.get("joint"),s.get("joint_mt"))
    if args.timing:
        timing(answers)
