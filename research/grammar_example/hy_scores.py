"""Recompute all S30-H outcomes and the small masked quality diagnostic."""
from __future__ import annotations

from collections import Counter
import json

from wassermark import grammar_verb as gv

from .evaluate import ci, verdict
from .hy_blind import MODELS,packets,translations
from .hy_tasks import N,exercises,reader,data
from .pilot import fixed_file,HERE,LANG
from .structure_scores import paired


def evaluate():
    rows=exercises()
    fixed_file(HERE/"hy_examples.json",rows)
    texts=translations()
    grades=json.loads((HERE/"hy_ratings.json").read_bytes())
    _,indices=packets()
    reviewed={}
    for name,ids in indices.items():
        for j,k in enumerate(ids):
            row=grades[name][j]
            assert k not in reviewed and row["id"]==j
            reviewed[k]=row["grade"]
    capped={r["id"] for r in json.loads((HERE/"hy_outputs.json").read_bytes()) if r["capped"]}
    report={}
    decisions=[]
    for j,direction in enumerate(("en-ru","ru-en")):
        group=[]
        for item in rows:
            i=item["id"]
            r=reader(i)
            old=gv.ge.Exercise(r.key.original)
            target=data(i)
            record=dict(id=i,direction=direction,issued=item["issued"],bits=8*len(target or b""))
            if item["issued"]:
                assert verdict(r.detect(item[LANG[j]]),target,True)=="correct"
            for m in MODELS:
                if not item["issued"]:
                    record[m]=dict.fromkeys(("primary","secondary","six","exact"),"unavailable")
                    continue
                text=texts[m][2*i+j]
                result=r.detect(text)
                rec=dict(shape=list(map(len,gv.extract(text))),
                         recognized=[s.issubset(c) for s,c in
                           zip(gv.extract(item[LANG[j]]),gv.extract(text),strict=True)],
                         capped=m=="hy" and 2*i+j in capped,
                         primary=verdict(result,target,True),
                         secondary=verdict(r.detect(text,alpha=.01),target,True),
                         six=verdict(old.detect(text),target,True),
                         exact=verdict(old.detect(text,exact=True),target,True))
                if (i,j,m) in reviewed:
                    rec["grade"]=reviewed.pop((i,j,m))
                record[m]=rec
            group.append(record)
        decisions.extend(group)
        comparison=paired(group,lambda r:r["marian"]["primary"]=="correct",
                          lambda r:r["hy"]["primary"]=="correct")
        models={}
        for m in MODELS:
            cases=[r[m] for r in group]
            scored=[record for record in cases if "grade" in record]
            n_good=sum(1 for r in cases if r["primary"]=="correct")
            by_bits=[sum(r["bits"]==b and r[m]["primary"]=="correct" for r in group)
                     for b in (0,8,16)]
            counts={k:dict(Counter(r[k] for r in cases))
                    for k in ("primary","secondary","six","exact")}
            parts=dict(n=len(scored),quality=sum(r["grade"]=="111" for r in scored),
                       meaning=sum(r["grade"][:2]=="11" for r in scored),
                       criteria=[sum(int(r["grade"][k]) for r in scored) for k in range(3)],
                       joint=sum(r["grade"]=="111" and r["primary"]=="correct" for r in scored),
                       detected=sum(r["primary"]=="correct" for r in scored),
                       loss_on_detected=sum(r["grade"][:2]!="11" and r["primary"]=="correct"
                                            for r in scored))
            models[m]=dict(counts=counts,ci=ci(n_good,N),by_bits=by_bits,audit=parts,
                           capped=sum(r.get("capped",False) for r in cases),
                           recognized=[sum(r["recognized"][i] for r in cases if "recognized" in r)
                                       for i in range(7)])
        checks=dict(coverage=models["hy"]["counts"]["primary"].get("correct",0)>=32,
                    no_wrong=not models["hy"]["counts"]["primary"].get("wrong",0),
                    two_bytes=models["hy"]["by_bits"][-1]>=9)
        report[direction]=dict(models=models,comparison=comparison,checks=checks)
    assert not reviewed
    return dict(passed=all(all(r["checks"].values()) for r in report.values()),
                languages=report,decisions=decisions)


if __name__=="__main__":
    report=evaluate()
    fixed_file(HERE/"hy_scores.json",report)
    for k,r in report["languages"].items():
        print(k,r["comparison"],r["checks"])
        for m,s in r["models"].items():
            print(m,s)
