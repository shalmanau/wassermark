"""Score S31-G after the eight-way masked assessments have been frozen."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time
import numpy as np
from scipy.stats import binomtest
from wassermark import cities as c,solar
from wassermark.daylight_reader import CautiousReader,DaylightKey
from wassermark.prose_generate import vocabulary
from .blind import permutation,presentation,raw
from .workload import HERE,TASKS,MODELS,OUTPUTS,locations,month,spec

ALPHAS=(.001,.01)


def transform(text,ids):
    yield "original",text
    yield "numbers",re.sub(r"\d+(?:\.\d+)?","",text)
    lookup=c.vocabulary()[1]
    matches=[(m,lookup.get(c.normalize(m[0]))) for m in c.TOKENS.finditer(text)]
    n,s,*_=c.TABLES[2]
    base=c.OFFSETS[2]
    for j,x in enumerate(ids):
        span=next((m.span() for m,k in matches if x==k),None)
        if span is None:
            continue
        a,b=span
        start,width=(base,n) if x<base+n else (base+n,s)
        z=x
        while z in ids:
            z=start+(z-start+1)%width
        name=c.vocabulary()[0][z]['names'][0]
        yield f"sub{j}",text[:a]+name+text[b:]
        yield f"del{j}",text[:a]+text[b:]
    blank=text
    for m,k in reversed(matches):
        if k in ids[:3]:
            blank=blank[:m.start()]+blank[m.end():]
    yield "three_names",blank


def label(hit,value):
    if value is None:
        return "fp" if hit.detected else "quiet"
    if not hit.detected:
        return "miss"
    return "correct" if (hit.bits,hit.value)==(16,value) else "wrong"


def time_example(reader,i):
    urn=[]
    key,val=spec(i)
    for _ in range(50):
        t=time.process_time_ns()
        solar.example(reader.cities.encode(16,val),month(i))
        urn.append((time.process_time_ns()-t)/1.e6)
    return urn


def stat(dev):
    return [float(round(x,6)) for x in np.percentile(dev,[50,95])]


def paired(a,b):
    one=sum(x and not y for x,y in zip(a,b,strict=True))
    two=sum(y and not x for x,y in zip(a,b,strict=True))
    p=float(binomtest(one,one+two).pvalue) if one+two else 1.
    return dict(gain=one,loss=two,p=p,adjusted=min(1.,2*p))


def analyze(rows,models):
    grades=json.loads((HERE/"ratings.json").read_bytes())
    labels={(i,m,a):v for i in range(len(TASKS)) for (m,a),v in
            zip(permutation(i),grades[str(i)],strict=True)}
    tok=vocabulary(models/"Qwen3-0.6B/tokenizer.json")
    data=[]
    speed=[]
    read={"s29":[],"r9b":[]}
    for i in range(len(TASKS)):
        key,value=spec(i)
        r=CautiousReader(tok,DaylightKey.demo(key))
        r.detect(r.cities.write(16,value))
        speed+=time_example(r,i)
        for m in MODELS:
            for a in OUTPUTS:
                v=value if a in ("calc","direct") else None
                src=rows[i,m,"core" if a in ("calc","neutral") else a]
                text=presentation(rows,i,m,a)
                row=dict(i=i,model=m,arm=a,rating=labels[i,m,a],words=len(text.split()),
                         tokens=src["tokens"],capped=src["capped"],seconds=src["seconds"],samples={})
                inputs=list(transform(text,locations(i,a)))
                if a in ("calc","neutral"):
                    inputs.append(("core",src["text"]))
                for tag,edited in inputs:
                    t=time.process_time_ns()
                    hit=r.cities.detect(edited,alpha=.001)
                    t1=time.process_time_ns()
                    scores=r.evaluate(edited)
                    t2=time.process_time_ns()
                    assert hit==r.cities.detect(edited,alpha=.01)
                    if tag=="original":
                        read["s29"].append((t1-t)/1e6)
                        read["r9b"].append((t2-t1)/1e6)
                    assert tag not in row["samples"],tag
                    row["samples"][tag]=[label(hit,v)]+[label(scores.decide(alpha),v) for alpha in ALPHAS]
                data.append(row)
    result=dict(example_ms=stat(speed),read_ms={k:stat(v) for k,v in read.items()})
    for j,name in enumerate(("s29","r9b_001","r9b_01")):
        result[name]={}
        for m in MODELS:
            groups={}
            joint={}
            for arm in OUTPUTS:
                subset=[r for r in data if r["model"]==m and r["arm"]==arm]
                assert len(subset)==16
                def outcome(row,tag):
                    return row['samples'].get(tag,('absent',)*3)[j]
                def tally(tag):
                    return dict(Counter(outcome(r,tag) for r in subset))
                def all_good(tag):
                    target="correct" if arm in ("calc","direct") else "quiet"
                    return sum(all(outcome(r,tag+str(i))==target for i in range(4)) for r in subset)
                strict=[r["rating"]=="111" for r in subset]
                joint[arm]=[s and outcome(r,"original")=="correct" for r,s in zip(subset,strict,strict=True)]
                groups[arm]=dict(rubric=[sum(int(r["rating"][i]) for r in subset) for i in range(3)],
                    strict=sum(strict),joint=sum(joint[arm]),original=tally("original"),numbers=tally("numbers"),
                    sub_all=all_good("sub"),del_all=all_good("del"),del3=tally("three_names"),core=tally("core"),
                    wrong=[(r["i"],tag) for r in subset for tag,vals in r["samples"].items() if vals[j]=="wrong"],
                    false=[(r["i"],tag) for r in subset for tag,vals in r["samples"].items() if vals[j]=="fp"],
                    capped=sum(r["capped"] for r in subset),mean_words=sum(r["words"] for r in subset)/16,
                    generated_tokens=sum(r["tokens"] for r in subset),seconds=sum(r["seconds"] for r in subset))
            changes=paired(*([r["rating"]=="111" for r in data if r["model"]==m and r["arm"]==arm]
                             for arm in ("calc","neutral")))
            p=paired(joint["calc"],joint["direct"])
            g=groups["calc"]
            gate=(g["joint"]>=12 and min(g["numbers"].get("correct",0),g["sub_all"],g["del_all"])>=15
                  and not g["wrong"] and changes["loss"]<=2)
            result[name][m]=dict(groups=groups,quality=changes,test=p,gate=gate)
            print(name,m,g["joint"],groups["direct"]["joint"],p,gate,flush=True)
    return dict(summary=result,documents=data)


def replay(models):
    records=json.loads((HERE/"answers.json").read_bytes())
    rows={(r["source"],r["model"],r["arm"]):r for r in records}
    assert len(rows)==96 and len(records)==96
    (HERE/"results.json").write_text(json.dumps(analyze(rows,models),indent=2)+"\n")


def export(root,models):
    rows,run=raw(root,models)
    records=[{k:r[k] for k in ("source","model","arm","seed","text","seconds","tokens","capped","forwards")}
             for r in rows.values()]
    (HERE/"answers.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n")
    (HERE/"run.json").write_text(json.dumps(run,indent=2)+"\n")


if __name__=="__main__":
    if len(sys.argv)==3:
        export(Path(sys.argv[2]),Path(sys.argv[1]))
    replay(Path(sys.argv[1]))
