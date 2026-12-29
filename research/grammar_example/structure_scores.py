"""Reproduce the locked S30d comparisons from public source, grades and outputs."""
from __future__ import annotations

from collections import Counter
import json

from scipy.stats import binomtest

from wassermark import grammar_verb as gv

from .evaluate import ci, verdict
from .pilot import HERE, LANG, fixed_file
from .structure_pilot import package,packets,writer,data,N,ARMS,ASSESSED


def grades(rows):
    reports=json.loads((HERE/"structure_ratings.json").read_bytes())
    _,ref=packets(rows)
    scores={}
    for name,ids in ref.items():
        for j,keys in enumerate(ids):
            r=reports[name][j]
            assert r["id"]==j
            for key in keys:
                if key in scores:
                    raise ValueError("Duplicate reference")
                scores[key]=r["grade"]
    return scores


def paired(rows,left,right):
    a=sum(bool(x and not y) for x,y in ((left(i),right(i)) for i in rows))
    b=sum(bool(y and not x) for x,y in ((left(i),right(i)) for i in rows))
    p=float(binomtest(a,a+b,p=.5,alternative="two-sided").pvalue) if a+b else 1.
    return dict(loss=a,gain=b,p=p,bonferroni=min(1.,2*p))


def analyze():
    rows=package()
    assert json.loads((HERE/"structure_examples.json").read_bytes())==json.loads(json.dumps(rows))
    review=grades(rows)
    mt=json.loads((HERE/"structure_translations.json").read_bytes())
    decisions=[]
    sent=sum(r["issued"] for r in rows)
    langs={}
    for lang in LANG:
        direction=lang+("-ru" if lang=="en" else "-en")
        group=[]
        for r in rows:
            i=r["id"]
            chooser=writer(i)
            old=gv.ge.Exercise(chooser.key.original)
            target=data(i)
            item=dict(id=i,lang=lang,issued=r["issued"],bits=8*len(target or b""),style=r["style"])
            for arm in (*ARMS,"six"):
                if not r["issued"]:
                    item[arm]=dict(primary="unavailable",secondary="unavailable",before="unavailable")
                    continue
                tag="full" if arm=="six" else arm
                t=mt[direction][tag][str(i)]
                z=r[tag][lang]
                receiver=old if arm=="six" else chooser
                hit=receiver.detect(t)
                obs=gv.extract(t)
                source=gv.extract(z)
                item[arm]=dict(words=len(z.split()),before=verdict(receiver.detect(z),target,True),
                               shape=list(map(len,obs)),
                               recognized=[s.issubset(c) for s,c in zip(source,obs)],
                               primary=verdict(hit,target,True),
                               secondary=verdict(receiver.detect(t,alpha=.01),target,True))
                if arm in ASSESSED:
                    item[arm]["grade"]=review.pop((i,arm,lang))
            group.append(item)
        decisions.extend(group)
        counts={}
        for arm in (*ARMS,"six"):
            values=[]
            for r in group:
                good=r[arm].get("grade")=="111" if arm in ASSESSED else None
                success=r[arm]["primary"]=="correct"
                if good is not None:
                    r[arm]["joint"]=good and success
                values.append(r[arm])
            obs=[x for x in values if x["primary"]!="unavailable"]
            summary={k:dict(Counter(v[k] for v in values)) for k in ("before","primary","secondary")}
            summary["avg_words"]=sum(v["words"] for v in obs)/sent if sent else None
            summary["by_bits"]=[sum(r["bits"]==b and r[arm]["primary"]=="correct"
                                    for r in group) for b in (0,8,16)]
            summary["primary_ci"]=ci(summary["primary"].get("correct",0),N)
            if arm in ASSESSED:
                q=sum(v.get("grade")=="111" for v in values)
                z=sum(v.get("joint",False) for v in values)
                summary.update(quality=q,quality_ci=ci(q,N),joint=z,joint_ci=ci(z,N))
                styles=[]
                for style in range(3):
                    subset=[r[arm] for r in group if r["style"]==style]
                    styles.append(dict(n=len(subset),quality=sum(v.get("grade")=="111" for v in subset),
                                       correct=sum(v["primary"]=="correct" for v in subset),
                                       joint=sum(v.get("joint",False) for v in subset)))
                summary.update(styles=styles)
            counts[arm]=summary
        base,full=counts["base"],counts["full"]
        gain=paired(group,lambda r:r["base"].get("joint"),lambda r:r["full"].get("joint"))
        gates=dict(coverage=sent>=46,quality=full["quality"]>=40,
                   own=full["before"].get("correct",0)==sent,
                   transfer=full["primary"].get("correct",0)>=32,
                   no_wrong=full["primary"].get("wrong",0)==0,
                   joint=full["joint"]>=30,retention=full["joint"]>=base["joint"]-2,
                   style=all(t["joint"]>=(7 if t["n"]==15 else 8) for t in full["styles"]))
        langs[direction]=dict(sent=sent,counts=counts,paired=gain,gates=gates)
    assert not review
    total=lambda a:sum(r["counts"][a]["quality"] for r in langs.values())
    retention=total("full")>=total("base")
    passed=retention and all(all(s["gates"].values()) for s in langs.values())
    realized=Counter(r["surface"][-1] for r in rows if r["issued"])
    return dict(passed=passed,retention=retention,issued=sent,
                overlap=sum(r["overlap"] for r in rows),
                changed=sum(r["choice"][0]!=r["choice"][1] for r in rows if r["issued"]),
                realized={str(k):v for k,v in sorted(realized.items())},
                languages=langs,decisions=decisions)


if __name__=="__main__":
    report=analyze()
    fixed_file(HERE/"structure_scores.json",report)
    for k,s in report["languages"].items():
        print(k,{a:v for a,v in s.items() if a!="counts"})
        for a,b in s["counts"].items():
            print(a,b)
    print({k:v for k,v in report.items() if k not in ("languages","decisions")})
