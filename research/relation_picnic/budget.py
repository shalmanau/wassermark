"""S19d. Pre-key expanded prices, sensitivity and one-vocabulary comparison."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from research.auto_rewrite.drafts import collect
from research.relation_payload.evaluate import check_rows
from research.relation_payload.screen import age,verdict
from wassermark.relation_picnic import JointGame,public_search
from .tasks import HERE,PROMPTS,THEMES,cases


def sample(text,game):
    start = time.process_time_ns()
    s = public_search(text,.001)
    prep = time.process_time_ns()
    h = s.decode(game) if s.cost else None
    end = time.process_time_ns()
    return s,h,(prep-start)*1.e-6,(end-start)*1.e-6


def timing(corpora):
    result = {}
    reader = JointGame(619401)
    for name,texts in corpora.items():
        prep,all_times,obs = [],[],[]
        for _ in range(12):
            for text in texts:
                s,_,a,b = sample(text,reader)
                prep.append(a)
                all_times.append(b)
                obs.append(s.cost>0)
        result[name] = dict(texts=len(texts),evaluations=len(prep),eligible=sum(obs),
                            search_ms=age(prep),end_to_end_ms=age(all_times))
    return result


def run(root):
    digest,result = check_rows(HERE/"outputs.jsonl")
    assert digest==json.loads((HERE/"gpu_evaluation.json").read_text())["output_sha256"]
    assert sorted(result)==list(range(72))
    eps = cases(False)
    corpora = {f"clean_{n}":[ep["text"] for ep in eps if ep["animals"]==n] for n in (8,10)}
    corpora["editor"] = [row["text"] for row in result.values()]
    corpora["ordinary"] = [row["text"] for row in collect(root)]
    data = {"sha256":digest,"timing":timing(corpora),"levels":{}}
    print(data["timing"],flush=True)
    for hs in (1,2,4,8,16):
        a = .001/hs
        records = []
        for i,row in sorted(result.items()):
            ep = eps[i//3]
            text,game = row["text"],JointGame(ep["seed"])
            plan = public_search(text,a)
            h = plan.decode(game)
            assert h==game.decode(text,soft=True,alpha=a)
            assert not h.detected or h.p<=plan.cost<=a
            records.append(dict(id=i,theme=ep["theme"],chosen=plan.theme,profile=plan.animals,
                                n=ep["animals"],change=list(PROMPTS)[i%3],
                                outcome=verdict(h,ep["data"]),p=h.p,cost=plan.cost,
                                numerator=plan.numerator,denominator=plan.denominator,
                                volume=plan.volume,radius=plan.radius))
        summary = {}
        for theme in THEMES:
            r = [x for x in records if x["theme"]==theme]
            counts = {k:Counter(x["outcome"] for x in r if x["change"]==k) for k in PROMPTS}
            summary[theme] = dict(eligible=sum(x["cost"]>0 for x in r),counts=counts)
        data["levels"][hs] = dict(alpha=a,rows=records,summary=summary)
        print(hs,summary,flush=True)
    (HERE/"budget.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("qwen7",type=Path)
    run(p.parse_args().qwen7)
