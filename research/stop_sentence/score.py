"""Paired S43 audit. Reuse unchanged S36-EN scores; only re-read altered strings."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.prose_generate import vocabulary, TOKENIZER_SHA
from wassermark.wordcode import words
from .blind import SOURCE, collect, perm, trim

HERE=Path(__file__).parent
LEVELS=(.01,.001)


def rating(q,m,a):
    grades=json.loads((HERE/"ratings.json").read_bytes())
    return grades[str(q)][perm(q).index((m,a))]


def review(tokenizer):
    old=json.loads((SOURCE/"results.json").read_bytes())["records"]
    index={(r["source"]+1,r["model"],r["arm"]):r for r in old}
    data=collect()
    assert len(index)==96
    rows=[]
    pool={}
    for (q,m,a),raw in sorted(data.items()):
        prior=index[q,m,a]
        assert prior["key"]==raw["key"] and prior["capped"]==raw["capped"]
        s=raw["text"]
        prefix=trim(s,raw["capped"])
        assert s.startswith(prefix)
        assert len(words(s))==prior["words"]
        p=prior["scores"]["rim1"]
        initial=dict(grade=prior["grade"],words=prior["words"],clean=p["clean"],worst=p["worst"])
        after=dict(initial,grade=rating(q,m,a),words=len(words(prefix)))
        if s!=prefix:
            k=raw["key"]
            if k not in pool:
                race=TrackRace(tokenizer,np.random.default_rng([8,k]).bytes(32))
                pool[k]=TrackReader(race,mode="rim1",scale=3)
            c=pool[k].certify(prefix)
            after.update(clean=c.clean,worst=c.worst)
            assert c.count==after["words"] and c.clean<=c.worst
        rows.append(dict(question=q,model=m,arm=a,capped=raw["capped"],changed=s!=prefix,
                         removed_words=initial["words"]-after["words"],
                         kept_chars=len(prefix),before=initial,after=after))
    return rows


def summary(rows):
    out=dict(n=len(rows),capped=sum(r["capped"] for r in rows),
             changed=sum(r["changed"] for r in rows),
             removed_words=sum(r["removed_words"] for r in rows))
    for stage in ("before","after"):
        values=[r[stage] for r in rows]
        out[stage]=dict(factual=sum(g["grade"][0]=="1" for g in values),
                        language=sum(g["grade"][1]=="1" for g in values),
                        quality=sum(g["grade"]=="11" for g in values),
                        words=sum(g["words"] for g in values),
                        median=median(g["words"] for g in values) if values else None)
        for level in LEVELS:
            out[stage][str(level)]={measure:sum(g[measure]<=level for g in values)
                                    for measure in ("clean","worst")}
            out[stage][str(level)]["joint"]=sum(
                g["worst"]<=level and g["grade"]=="11" for g in values)
            out[stage][str(level)]["quality_detected"]=sum(
                g["clean"]<=level and g["grade"]=="11" for g in values)
    out["quality_transitions"]=Counter(
        str(int(r["before"]["grade"]=="11"))+str(int(r["after"]["grade"]=="11")) for r in rows)
    out["identical_grades"]=sum(r["before"]["grade"]==r["after"]["grade"] for r in rows)
    return out


def analyze(rows):
    stats={}
    for m in ("ar","fast","both"):
        for a in ("plain","tracks","both"):
            sample=[r for r in rows if r["model"]==m or m=="both"]
            sample=[r for r in sample if r["arm"]==a or a=="both"]
            for change in (None,True,False):
                code={None:"all",True:"trim",False:"same"}[change]
                stats[f"{m}-{a}-{code}"]=summary([r for r in sample if change is None or r["changed"]==change])
    gates={}
    for m in ("ar","fast"):
        after=stats[f"{m}-tracks-all"]["after"]
        gates[m]=bool(after["0.01"]["clean"]>=8 and after["0.01"]["worst"]>=5
                      and after["0.01"]["joint"]>=4 and after["0.001"]["joint"]>=2
                      and after["quality"]+2>=stats[f"{m}-plain-all"]["after"]["quality"])
    a=stats["both-tracks-all"]
    gates["combined"]=all(gates.values()) and (
        a["after"]["quality"]>=a["before"]["quality"]+3
        and a["after"]["0.01"]["worst"]+1>=a["before"]["0.01"]["worst"])
    return dict(gates=gates,groups=stats,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--out",type=Path,default=HERE/"results.json")
    args=p.parse_args()
    obs=analyze(review(vocabulary(args.tokenizer)))
    docs=[SOURCE/"answers.json",HERE/"ratings.json"]
    obs["hashes"]={f"{f.parent.name}/{f.name}":hashlib.sha256(f.read_bytes()).hexdigest() for f in docs}
    # The upstream summary includes variable timing fields. Keep only the
    # baseline quantities used here, which can be independently reproduced.
    fixed=[(r["question"],r["model"],r["arm"],r["before"]) for r in obs["rows"]]
    obs["hashes"]["before"]=hashlib.sha256(json.dumps(fixed,sort_keys=True).encode()).hexdigest()
    obs["hashes"]["tokenizer"]=TOKENIZER_SHA
    txt=json.dumps(obs,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if args.out.exists() and args.out.read_text()!=txt:
        raise ValueError("Choose a different output file")
    args.out.write_text(txt)
    print(obs["gates"])
    for k,x in obs["groups"].items():
        if k.startswith("both") or k.endswith("all"):
            print(k,x["n"],x["capped"],x["changed"],x["removed_words"],x["quality_transitions"])
            for state in ("before","after"):
                g=x[state]
                print("  ",g["factual"],g["language"],g["quality"],g["words"],g["0.01"],g["0.001"])
