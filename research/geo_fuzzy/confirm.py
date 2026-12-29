"""Prespecified bilingual holdout. Output decisions, not text, during analysis."""
from collections import Counter
import json
from pathlib import Path
import resource
import sys
import numpy as np

from research.geo_editor.tasks import cases as previous
from .blind import load,grades
from .screen import evaluate,compare,LEVELS,VARIANTS
from .tasks import cases,c


def summarize(group):
    active=[r for r in group if r["marked"]]
    negative=[r for r in group if not r["marked"]]
    audit=[r for r in active if r["rating"]]
    assert len(active)==36 and len(negative)==12 and len(audit)==12
    scores={}
    for k in VARIANTS:
        scores[k]=dict(totals=Counter(r[k] for r in active),negative=Counter(r[k] for r in negative),
                       paired=compare(active,k),
                       widths={w:Counter(r[k] for r in active if r["width"]==w) for w in (0,8,16)},
                       joint=sum(r["rating"]=="111" and r[k]=="right" for r in audit))
    main,base=scores["weighted"],scores["base"]
    readable=(main["totals"]["right"]>=28 and main["widths"][16]["right"]>=8 and
              main["totals"]["right"]>=base["totals"]["right"]+4 and
              not main["totals"]["wrong"] and not main["negative"]["false"])
    return dict(results=scores,n_audited=len(audit),truncated=sum(r["capped"] for r in group),
                tokens=sum(r["tokens"] for r in group),rubric=[sum(int(r["rating"][i]) for r in audit) for i in range(3)],
                strict=sum(r["rating"]=="111" for r in audit),reading_gate=readable,
                paired_gate=main["paired"]["adjusted_2"]<=.05,quality_gate=main["joint"]>=8)


def intersection(old,new):
    a,b=({j for r in cases for j in r["ids"]} for cases in (old,new))
    source,target=({frozenset(r["ids"]) for r in cases} for cases in (old,new))
    return dict(n_before=len(a),n_after=len(b),fresh=len(b-a),overlap_names=len(a&b),
                shared_quartets=len(source&target),fresh_mentions=sum(i not in a for r in new for i in r["ids"]))


def run(root,folder,out):
    info,outputs=load(root)
    scores=grades(folder,outputs)
    book=cases()
    for r in book:
        for lang in ("en","ru"):
            assert c.extract(r[lang])==frozenset(r["ids"])
    tasks=("to_ru","from_ru")
    rows,timing=evaluate([(task,r) for r in book for task in tasks],outputs)
    for r in rows:
        meta=outputs[r["id"]]
        r.update(rating=scores.get(r["id"]),capped=meta["capped"],tokens=meta["tokens"])
    stats={str(a):{tag:summarize([r for r in rows if r["alpha"]==a and r["task"]==tag]) for tag in tasks}
           for a in LEVELS}
    gate={k:all(s[k] for s in stats["0.001"].values()) for k in ("reading_gate","quality_gate","paired_gate")}
    old=previous()
    match=dict(all=intersection(old,book),
               main=intersection([r for r in old if r["marked"] and not r["wide"]],
                                 [r for r in book if r["marked"]]))
    result=dict(stats=stats,session=info,overlap=match,timing=timing,records=rows,gate=gate,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    out.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)+"\n")
    for tag in tasks:
        v=stats["0.001"][tag]
        print(tag,{k:d['totals'] for k,d in v["results"].items()},v["rubric"],v["strict"],v["results"]["weighted"])
    print(gate,match)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
