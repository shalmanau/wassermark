"""Reproduce the R9c routing experiment without running any language model."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys
import time

import numpy as np

from research.combined9 import reserve as old,trial
from research.geo_coordinates.cheap import label
from research.geo_editor import blind as editor
from research.solar import score
from wassermark import cities as c
from wassermark.daylight_reader import CautiousReader,DaylightKey,reserve_request
from wassermark.event_reader import UniversalReader
from wassermark.fuzzy_reader import FuzzyReader,FuzzyScores
from wassermark.prose_generate import vocabulary

from . import blind


HERE=Path(__file__).parent
LEVELS=(.001,.01)


def route(text):
    request=reserve_request(text)
    if request is None:
        return "R8"
    return "S29" if request[1] else "lists"


def positive():
    trial.check()
    count=defaultdict(Counter)
    for seed in trial.KEYS:
        reader=FuzzyReader(None,DaylightKey.demo(seed))
        for family in ("events","daylight"):
            for bits in range(0,65 if family=="events" else 17,8):
                for value,_,attack,text in trial.cases(reader,seed,family,bits):
                    scores=reader.evaluate(text)
                    a,b=[scores.decide(level) for level in LEVELS]
                    ok=a==b and (a.detected,a.bits,a.value,a.channels)==(True,bits,value,(family,))
                    count[family][attack+("_correct" if ok else "_error")]+=1
    assert sum(count["events"].values())==5400 and sum(count["daylight"].values())==2700
    return count


def drop():
    # Keep trial generation bit-for-bit aligned with combined9.reserve.drop.
    demo=FuzzyReader(None,DaylightKey.demo(634617))
    result={str(a):defaultdict(Counter) for a in LEVELS}
    errors=[]
    for lang_id,lang in enumerate(c.LANGS):
        for bits,num in ((0,None),(8,41),(16,56000)):
            text=demo.cities.write(bits,num,lang=lang)
            rng=np.random.default_rng([634613,bits,lang_id])
            tokens=c.TOKENS.findall(text)
            positions=[i for i,w in enumerate(tokens) if c.extract(w)]
            assert len(positions)==4
            for i in range(24):
                lost=set(rng.choice(len(tokens),3,replace=False).tolist()) if i>=12 else (
                    set(positions)-{positions[i]} if i<4 else
                    set(rng.choice(positions,2,replace=False).tolist()) | {
                    int(rng.choice([j for j in range(len(tokens)) if j not in positions]))})
                assert len(lost)==3
                edited=" ".join(w for i,w in enumerate(tokens) if i not in lost)
                before=CautiousReader.evaluate(demo,edited)
                after=demo.evaluate(edited)
                key=f"{len(set(positions)&lost)}_names"
                for a in LEVELS:
                    prev=label(before.decide(a),bits,num)
                    now=label(after.decide(a),bits,num)
                    result[str(a)][key][f"{prev}/{now}"]+=1
                    if now=="wrong":
                        errors.append(dict(lang=lang,bits=bits,idx=i,lost=sorted(lost),
                                           level=a,p=after.decide(a).p))
    return dict(result,errors=errors)


def translations(create,source):
    input_data,records,tasks=(
        (editor,"screen.json",tuple(editor.INSTR)) if source=="S29-E" else
        (blind,"confirm.json",("to_ru","from_ru")))
    book=input_data.cases()
    _,outputs=input_data.load(input_data.HERE)
    previous={(r["id"],r["alpha"]):r for r in json.loads((HERE/records).read_bytes())["records"]}
    stats={str(a):defaultdict(Counter) for a in LEVELS}
    log=[]
    elapsed=defaultdict(list)
    for i,row in sorted(outputs.items()):
        r=book[i//len(tasks)]
        task=tasks[i%len(tasks)]
        reader=create(r["key"])
        text=row["text"]
        start=time.process_time_ns()
        scores=reader.evaluate(text)
        duration=(time.process_time_ns()-start)/1.e6
        path=route(text)
        elapsed[path].append(duration)
        assert isinstance(scores,FuzzyScores)==(path=="lists")
        before=CautiousReader.evaluate(reader,text)
        for a in LEVELS:
            reference=previous[i,a]
            assert reference["task"]==task and reference["wide"]==r["wide"]
            group=stats[str(a)][task+("_wide" if r["wide"] else "")]
            group[path]+=1
            prev=label(before.decide(a),r["bits"],r["num"],r["marked"])
            now=label(scores.decide(a),r["bits"],r["num"],r["marked"])
            if path=="lists":
                assert prev in ("silent","negative")
                assert now==reference["weighted"]
            else:
                assert now==prev
            for k,v in (("r9b",prev),("r9c",now),("f",reference["weighted"])):
                group[f"{k}_{v}"]+=1
            if prev!=now:
                group["gain" if now=="right" else "regression"]+=1
            if (source=="S29-E" and i==369) or (source=="S31-F2" and i in (65,69,85)) or now in ("false","wrong"):
                log.append(dict(id=i,alpha=a,route=path,r9b=prev,r9c=now,lists=reference["weighted"],
                                exact=len(c.extract(text))))
    times={k:np.percentile(v,[50,95]).round(5).tolist() for k,v in elapsed.items()}
    return dict(counts=stats,examples=log,cpu_median_p95_ms=times)


def solar(create):
    records=json.loads((score.HERE/"answers.json").read_bytes())
    rows={(r["source"],r["model"],r["arm"]):r for r in records}
    previous={(r["i"],r["model"],r["arm"]):r["samples"]
              for r in json.loads((score.HERE/"results.json").read_bytes())["documents"]}
    assert len(rows)==len(records)==96
    stats={str(a):defaultdict(Counter) for a in LEVELS}
    count=Counter()
    changes=[]
    for i in range(len(score.TASKS)):
        key,value=score.spec(i)
        reader=create(key)
        for m in score.MODELS:
            for arm in score.OUTPUTS:
                v=value if arm in ("calc","direct") else None
                src=rows[i,m,"core" if arm in ("calc","neutral") else arm]
                text=score.presentation(rows,i,m,arm)
                inputs=list(score.transform(text,score.locations(i,arm)))
                if arm in ("calc","neutral"):
                    inputs.append(("core",src["text"]))
                for tag,edited in inputs:
                    scores=reader.evaluate(edited)
                    path=route(edited)
                    count[path]+=1
                    assert isinstance(scores,FuzzyScores)==(path=="lists")
                    for j,a in enumerate(LEVELS,1):
                        prior=previous[i,m,arm][tag][j]
                        hit=scores.decide(a)
                        status=score.label(hit,v)
                        group=stats[str(a)]["three_names" if tag=="three_names" else "rest"]
                        group[f"{prior}/{status}"]+=1
                        if prior!=status:
                            changes.append(dict(i=i,model=m,arm=arm,edit=tag,level=a,before=prior,
                                                now=status,p=hit.p))
                        if tag=="three_names" and hit.detected:
                            group["unexpected"]+=1
    assert sum(count.values())==1438
    return dict(routes=count,labels=stats,changes=changes)


def legacy(folder,create):
    # This is an eligibility check for unchanged branches. Re-score every change.
    d=defaultdict(Counter)
    changed=[]
    def visit(group,keys,text):
        path=route(text)
        d[group][path]+=1
        if path=="R8":
            return
        for key in keys:
            r=create(key)
            readers=(UniversalReader.evaluate(r,text),CautiousReader.evaluate(r,text),r.evaluate(text))
            for a in LEVELS:
                y=[z.decide(a) for z in readers]
                if not y[0]==y[1]==y[2]:
                    changed.append(dict(group=group,key=key,level=a,detections=[z.detected for z in y]))

    for group,docs in old.screen.groups(folder):
        for text,_ in docs:
            visit(group,old.screen.KEYS,text)
    origins=old.screen.e_cases()
    for i,text in sorted(old.screen.readlines(old.screen.E/"outputs.jsonl").items()):
        row=origins[i//len(old.screen.INSTR)]
        visit("entities_E",[row["seed"]],text)
    for seed,_,_,_,text in old.sources():
        visit("R4",[seed],text)
    for row in json.loads((old.screen.HERE.parent/"authoring/answers.json").read_bytes())['records']:
        seed,_,_,_=old.parameters(row['source'])
        visit("S25",[seed],row["text"])
    for group,seeds in (("order",old.SEEDS),("examples",range(631611,631635)),("editorial",old.SEEDS),("story",old.STORY)):
        for seed in seeds:
            k=old.UniversalKey.demo(seed)
            r=create(seed)
            items=(old.measurements(seed,k,r) if group=="examples" else
                   old.list_cases(k,r) if group=="order" else
                   old.sentence_cases(k,r) if group=="editorial" else old.stories(k,seed))
            for *_,text in items:
                if text is not None:
                    visit(group,[seed],text)
    assert sum(sum(row.values()) for row in d.values())==35942
    return dict(counts=d,changes=changed)


def run(folder,tok,out):
    tokens=vocabulary(tok)
    @lru_cache(maxsize=3)
    def create(seed):
        return FuzzyReader(tokens,DaylightKey.demo(seed))

    result={}
    for key,fn in [("S29-E",lambda:translations(create,"S29-E")),
                   ("S31-F2",lambda:translations(create,"S31-F2")),
                   ("S31-G",lambda:solar(create)),("three",drop),("main",positive),
                   ("legacy",lambda:legacy(folder,create))]:
        result[key]=fn()
        print(key,"done",flush=True)
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
