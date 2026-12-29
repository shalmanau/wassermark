"""Recompute the S30b locked primary analysis, preserving failed candidates."""
from collections import Counter
import json

from scipy.stats import binomtest

from wassermark import grammar_verb as gv

from .evaluate import ci, verdict
from .pilot import HERE, LANG, fixed_file
from .verb_pilot import package,packets,writer,data,N


def grades(rows):
    reports=json.loads((HERE/"verb_ratings.json").read_bytes())
    _,ref=packets(rows)
    scores={}
    for name,ids in ref.items():
        for j,key in enumerate(ids):
            r=reports[name][j]
            assert r["id"]==j and key not in scores
            scores[key]=r["grade"]
    return scores


def analyze():
    rows=package()
    assert json.loads((HERE/"verb_examples.json").read_bytes())==json.loads(json.dumps(rows))
    review=grades(rows)
    mt=json.loads((HERE/"verb_translations.json").read_bytes())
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
            item=dict(id=i,lang=lang,issued=r["issued"],bits=8*len(target or b""))
            if r["issued"]:
                t=mt[direction]["variable"][str(i)]
                y=mt[direction]["found"][str(i)]
                z=r["variable"][lang]
                hit=chooser.detect(t)
                obs=gv.extract(t)
                source=gv.extract(z)
                item.update(grade=review.pop((i,lang)),words=len(z.split()),
                            before=verdict(chooser.detect(z),target,True),
                            shape=list(map(len,obs)),recognized=[s.issubset(c) for s,c in zip(source,obs)],
                            verb=next(iter(source[-1])),primary=verdict(hit,target,True),
                            secondary=verdict(chooser.detect(t,alpha=.01),target,True),
                            ablation=verdict(old.detect(t),target,True),
                            found=verdict(old.detect(y),target,True))
            group.append(item)
        decisions.extend(group)
        quality=sum(r.get("grade")=="111" for r in group)
        n_by_criterion=[sum(r.get("grade","000")[j]=="1" for r in group) for j in range(3)]
        counts={}
        for name in ("before","primary","secondary","ablation","found"):
            result=dict(Counter(r.get(name,"unavailable") for r in group))
            k=result.get("correct",0)
            by_bits=[sum(r["bits"]==b and r.get(name)=="correct" for r in group) for b in (0,8,16)]
            counts[name]=dict(result=result,correct=k,ci=ci(k,N),by_bits=by_bits)
        gain=sum(r.get("primary")=="correct" and r.get("ablation")!="correct" for r in group)
        loss=sum(r.get("ablation")=="correct" and r.get("primary")!="correct" for r in group)
        p=binomtest(gain,gain+loss,p=.5,alternative="two-sided").pvalue if gain+loss else 1.
        gates=dict(coverage=sent>=46,quality=quality>=40,own=counts["before"]["correct"]==sent,
                   transfer=counts["primary"]["correct"]>=32,
                   no_wrong=counts["primary"]["result"].get("wrong",0)==0)
        if lang=="en":
            gates["progress"]=gain-loss>=4
        stats=dict(sent=sent,quality=quality,quality_by_criterion=n_by_criterion,
                   quality_ci=ci(quality,N),joint=sum(r.get("grade")=="111"
                                                     and r.get("primary")=="correct" for r in group),
                   recognized=[sum(r["recognized"][j] for r in group if r["issued"]) for j in range(7)],
                   avg_words=sum(r.get("words",0) for r in group)/sent if sent else None,
                   counts=counts,gain=gain,loss=loss,p=p,bonferroni=min(1.,2*p),
                   gates=gates,passed=all(gates.values()))
        langs[direction]=stats
    assert not review
    return dict(passed=all(s["passed"] for s in langs.values()),languages=langs,decisions=decisions)


if __name__=="__main__":
    report=analyze()
    fixed_file(HERE/"verb_scores.json",report)
    for k,s in report["languages"].items():
        print(k,{a:v for a,v in s.items() if a!="counts"})
        for a,b in s["counts"].items():
            print(a,b)
