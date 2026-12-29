"""Prespecified paired comparisons and blind acceptability, with an R9 compatibility check."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import binomtest
from wassermark import cities as c
from wassermark.daylight_reader import DaylightKey,DaylightReader,daylight
from wassermark.prose_generate import vocabulary
from .blind import load,grades
from .tasks import HERE,cases,INSTR

LEVELS=(.001,.01)


def verdict(hit,case):
    if not hit.detected:
        return "miss" if case["marked"] else "quiet"
    if not case["marked"]:
        return "fp"
    return "correct" if (hit.bits,hit.value)==(case["bits"],case["num"]) else "wrong"


def summary(data):
    valid=[r for r in data if r.get("rating")]
    marked=[r for r in data if r["marked"]]
    return dict(counts=dict(Counter(r["result"] for r in data)),
                no_sub=sum(r["erasure"] for r in marked),exact=sum(r["exact"] for r in marked),
                r9=[dict(Counter(r["r9"][j] for r in data)) for j in range(len(LEVELS))],
                capped=sum(r["capped"] for r in data),audit=len(valid),
                rubric=[sum(int(r["rating"][i]) for r in valid) for i in range(3)],
                strict=sum(r["rating"]=="111" for r in valid),
                joint=sum(r["rating"]=="111" and r["result"]=="correct" for r in valid))


def test(pairs):
    a=sum(x and not y for x,y in pairs)
    b=sum(y and not x for x,y in pairs)
    p=binomtest(a,a+b).pvalue if a+b else 1.
    return dict(n=len(pairs),gain=a,loss=b,p=p,p_adjusted=min(1.,p*12))


def analyze(root,ratings,tok,out):
    labels=grades(ratings)
    run,outputs=load(root)
    records=[]
    times=[]
    book=cases()
    tokens=vocabulary(tok)
    for k,item in enumerate(book):
        r=DaylightReader(tokens,DaylightKey.demo(item["key"]))
        for j,task in enumerate(INSTR):
            row=k*len(INSTR)+j
            text=outputs[row]['text']
            t=time.process_time_ns()
            answer=r.cities.detect(text,alpha=.001)
            times.append((time.process_time_ns()-t)/1.e6)
            assert answer==r.cities.detect(text,alpha=.01)
            result=verdict(answer,item)
            observed=c.extract(text)
            chosen=c.public(observed)
            loss_only=result=="correct" and answer.matched==len(chosen[1])
            joint=r.evaluate(text)
            common=[verdict(joint.decide(a),item) for a in LEVELS]
            records.append(dict(row=row,i=item['i'],task=task,marked=item["marked"],wide=item["wide"],
                                width=item["width"],result=result,p=answer.p,match=answer.matched,
                                retained=len(observed.intersection(item['ids'])),extra=len(observed-set(item['ids'])),
                                erasure=loss_only,exact=loss_only and answer.matched==4,
                                r9=common,topic=daylight(text) is not None,rating=labels.get(row),
                                capped=outputs[row]['capped']))
    groups={}
    for task in INSTR:
        base=[r for r in records if r["task"]==task and not r["wide"]]
        alt={r['i']:r for r in records if r["task"]==task and r["wide"]}
        eligible=[r for r in base if r["marked"]]
        subset=[r for r in eligible if r["i"] in alt]
        pairs=[(r["result"]=="correct",alt[r["i"]]["result"]=="correct") for r in subset]
        ablation=[(r["result"]=="correct",r["erasure"]) for r in eligible]
        g=groups[task]=dict(primary=summary(base),small=summary(subset),wide=summary(list(alt.values())),
                            by_width=[summary([r for r in base if r["width"]==b]) for b in (0,8,16)],
                            primary_vs_wide=test(pairs),correction_vs_loss=test(ablation))
        print(task,g['primary'],[x["counts"].get("correct",0) for x in g["by_width"]],g["primary_vs_wide"])
    main=[r for r in records if r["task"]!="summary" and not r["wide"]]
    losses=[r["row"] for r in main if r["result"]=="correct" and r["r9"]!=["correct"]*2]
    problems=[r["row"] for r in records if r["result"] in ("wrong","fp")]
    other=[r["row"] for r in records if set(r["r9"]) & {"wrong","fp"}]
    changes=[r["row"] for r in records if r["r9"]!=[r["result"]]*2]
    eligible=all(groups[tag]["by_width"][2]["counts"].get("correct",0)>=goal
                 for tag,goal in (("rewrite",10),("to_ru",8),("from_ru",8)))
    status=dict(main=summary(main),incorrect=problems,r9_failures=other,r9_losses=losses,
                changes=changes,gate=eligible and not problems and summary(main)["joint"]>=18,
                r9_gate=not other and 20*len(losses)<=summary(main)["counts"].get("correct",0))
    print("Combined:",status)
    out.write_text(json.dumps(dict(status=status,groups=groups,ms=np.percentile(times,[50,95,99]).tolist(),
                                   records=records),indent=2)+"\n")


if __name__=="__main__":
    analyze(*map(Path,sys.argv[1:]))
