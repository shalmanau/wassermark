"""S19b. Paired outcomes of two scenarios, no tuning on the 72 editor responses."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import shutil
import time

from research.relation_payload.evaluate import LEVELS,check_rows,intact,recover_question
from research.relation_payload.screen import age,verdict
from wassermark.relation_payload import extract
from wassermark.relation_picnic import JointGame,choose
from .tasks import HERE,PROMPTS,TEST,THEMES,cases,rows

ROLES = ("artist","city","item","frame")
MAIN = "strict_0.001"


def one(ep,route,kind):
    text = route["text"]
    reader = JointGame(ep["seed"])
    selected,canonical = choose(text)
    m,observed = extract(canonical) if canonical else (0,())
    n,truth = ep["animals"],ep["graph"]
    details = {}
    for j,c in enumerate(truth):
        seen = observed[j] if j<len(observed) else frozenset()
        details[ROLES[j]] = dict(match=len(c&seen),missing=sorted(c-seen),extra=sorted(seen-c))
    in_channel = m==n and all(len(d["missing"])+len(d["extra"])<=2 for d in details.values())
    solution = m==n and recover_question(observed)==recover_question(truth)
    outcomes,seconds = {},{}
    for a in LEVELS:
        for method in ("strict","soft"):
            start = time.process_time_ns()
            h = reader.decode(text,alpha=a,soft=method=="soft")
            if a==.001:
                seconds[method] = (time.process_time_ns()-start)/1.e6
            label = verdict(h,ep["data"])
            if in_channel:
                assert label=="correct" and h.cost==0
            outcomes[f"{method}_{a}"] = dict(outcome=label,p=h.p,reason=h.reason,
                                              cost=h.cost,volume=h.volume)
            if method=="strict":
                exact = label if intact(observed,m) else "refused"
                outcomes[f"exact_{a}"] = dict(outcome=exact)
    return dict(id=route["id"],pair=ep["id"]//2,seed=ep["seed"],kind=kind,n=n,
                theme=ep["theme"],chosen=selected,profile=m,edges=details,
                agreement=solution,in_channel=in_channel,truncated=route["capped"],
                ms=seconds,reads=outcomes)


def summarize(cell):
    assert len(cell)==6
    edges = {}
    for role in cell[0]["edges"]:
        cols = [s["edges"][role] for s in cell]
        edges[role] = dict(match=sum(x["match"] for x in cols),target=sum(s["n"] for s in cell),
                           extra=sum(len(x["extra"]) for x in cols))
    outcomes = {}
    for method in cell[0]["reads"]:
        labels = Counter(row["reads"][method]["outcome"] for row in cell)
        outcomes[method] = {k:labels[k] for k in ("correct","refused","wrong")}
    return dict(n=len(cell),theme=sum(s["chosen"]==s["theme"] for s in cell),
                profile=sum(s["n"]==s["profile"] for s in cell),edges=edges,
                solution_from_edges=sum(s["agreement"] for s in cell),
                in_channel=sum(s["in_channel"] for s in cell),
                truncated=sum(s["truncated"] for s in cell),
                speed={k:age([s["ms"][k] for s in cell]) for k in cell[0]["ms"]},counts=outcomes)


def paired(observations):
    def ok(row):
        return row["reads"][MAIN]["outcome"]=="correct"

    groups = {}
    for row in observations:
        arms = groups.setdefault((row["pair"],row["kind"]),{})
        assert row["theme"] not in arms
        arms[row["theme"]] = row
    assert len(groups)==36
    cells = {}
    for prompt in PROMPTS:
        effect = {}
        for seed in TEST:
            pairs = [(d["concert"],d["picnic"]) for (i,k),d in groups.items()
                     if k==prompt and d["picnic"]["seed"]==seed]
            assert len(pairs)==4
            gained = [b["pair"] for a,b in pairs if ok(b) and not ok(a)]
            lost = [b["pair"] for a,b in pairs if ok(a) and not ok(b)]
            effect[seed] = dict(rescued=gained,lost=lost,net=len(gained)-len(lost))
        net = [b["net"] for b in effect.values()]
        positive = sum(x>0 for x in net)
        active = sum(x!=0 for x in net)
        p = sum(comb(active,i) for i in range(positive,active+1))/2**active
        cells[prompt] = dict(keys=effect,net=sum(net),one_sided_sign_p=p)
    return cells


def evaluate(routes):
    episodes = cases(False)
    labels = list(PROMPTS)
    observations = []
    for i,route in sorted(routes.items()):
        index,j = divmod(i,len(labels))
        observations.append(one(episodes[index],route,labels[j]))
    cells = {}
    for n in (8,10):
        for kind in PROMPTS:
            for theme in THEMES:
                subset = [row for row in observations if (row["n"],row["kind"],row["theme"])==
                          (n,kind,theme)]
                s = summarize(subset)
                cells[f"{n}_{kind}_{theme}"] = s
                print(n,kind,theme,s["solution_from_edges"],s["edges"]["item"]["match"],
                      *(s["counts"][f"{k}_0.001"]["correct"] for k in ("exact","strict","soft")),
                      flush=True)
    by_key = paired(observations)

    def good(n,kind,t):
        return cells[f"{n}_{kind}_{t}"]["counts"][MAIN]["correct"]

    gates = dict(each_minimum=all(good(n,k,"picnic")>=4 for n in (8,10) for k in PROMPTS),
                 no_wrong=not any(row["reads"][MAIN]["outcome"]=="wrong"
                                  for row in observations if row["theme"]=="picnic"),
                 ru_gain=by_key["ru"]["net"]>=4,
                 en_de_preserved=all(good(n,k,"picnic")>=good(n,k,"concert")-1
                                     for k in ("rewrite","de") for n in (8,10)))
    print("gate",gates,"paired",by_key,flush=True)
    return dict(passed=all(gates.values()),gates=gates,cells=cells,
                paired=by_key,details=observations)


def main(source):
    raw = json.loads((source/"run.json").read_text())
    digest,inputs = check_rows(HERE/"gpu_input.jsonl")
    assert list(inputs.values())==rows() and raw["data"]==digest
    result_hash,result = check_rows(source/"outputs.jsonl")
    assert sorted(result)==list(range(raw["n"]))==list(range(len(inputs)))==list(range(72))
    for k,out in result.items():
        assert out["limit"]==inputs[k]["limit"]
    report = dict(input_sha256=digest,output_sha256=result_hash,**evaluate(result))
    if source.resolve()!=HERE.resolve():
        for name in ("run.json","outputs.jsonl"):
            shutil.copyfile(source/name,HERE/name)
    (HERE/"gpu_evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,nargs="?",default=HERE)
    main(p.parse_args().source)
