"""Fresh-seed confirmation of the frozen geographical task."""

import argparse
from collections import Counter
from pathlib import Path
import random

from . import typed
from .audit import judgement, load
from .geo_answer import QUESTIONS, TABLE, extract, render, tokens
from .geo_audit import read_mask, remove_first
from .geo_trial import RULES
from .trial import dump, JUDGES


MESSAGES=(b"hu",)*12+tuple(map(bytes.fromhex,
    "0002 0010 0020 00ab 0200 0fff 7f00 80ff 9a00 b90d d092 efff".split()))
HERE=Path(__file__).parent


def cases(index=None):
    if index is None:
        index=typed.Index()
    for i,raw in enumerate(MESSAGES,1):
        book=typed.Book(index,69700+i)
        values=book.write(raw)
        for lang in QUESTIONS:
            text=render(values,lang)
            clean=text.replace("“","").replace("”","")
            assert tokens(clean)==tokens(text)
            yield f"{i:02}-{lang}", i, raw, len(values), values, lang, clean


def mask(folder):
    rows=list(cases())
    ref="\n".join(f"{r['country_ru']} — {r['capital_ru']} / "
                  f"{r['country_en']} — {r['capital_en']}"
                  for r in sorted(TABLE,key=lambda r:r["country_ru"]))
    for j,name in enumerate(JUDGES):
        subset=[(key,QUESTIONS[lang],text)
                for key,i,_,_,_,lang,text in rows if (i-1)%12//2==j
                and (lang=="ru")== (i%2==1)]
        assert len(subset)==4
        random.Random(69850+j).shuffle(subset)
        out=folder/name
        dump(out/"items.json",[dict(id=i,question=q,text=text)
                               for i,(_,q,text) in enumerate(subset,1)])
        (out/"RULES.md").write_text(RULES+"\n"+ref+"\n")
        dump(folder/(name+".json"),[key for key,_,_ in subset])


def score(manual,marian):
    old={tuple(r["ids"]) for r in load(HERE/"geo_outputs.json")}
    idx=typed.Index()
    aggr,records={},[]
    seen=set()
    for key,i,raw,k,x,lang,text in cases(idx):
        b=typed.Book(idx,69700+i)
        assert extract(text)==x and b.read(x).raw==raw
        seen.add(tuple(sorted(x)))
        row=dict(key=key,seed=69700+i,raw=raw.hex(),ids=sorted(x),lang=lang,source=text,
                 marian=marian[key])
        channels=["marian"]
        if key in manual:
            row.update(manual[key])
            channels+=["retell","translated"]
            if row["grade"]=="1111":
                aggr.setdefault("quality",Counter())[str(k)]+=1
        row["checks"]={}
        for channel in channels:
            m=judgement(extract(row[channel]),x,b,raw)
            dl=judgement(remove_first(row[channel]),x,b,raw)
            m.update(delete_first=dl["correct"],delete_wrong=dl["wrong"])
            row["checks"][channel]=m
            tgt=channel+"-"+str(k)+("-"+lang if channel=="marian" else "")
            a=aggr.setdefault(tgt,Counter())
            a["n"]+=1
            a.update({name:int(v) for name,v in m.items() if isinstance(v,bool)})
        records.append(row)
    aggr["sets"]={"distinct":len(seen),"in_prior":len(old & seen)}
    for name,d in sorted(aggr.items()):
        print(name,dict(d))
    return records,aggr


def check():
    obs=load(HERE/"confirm_outputs.json")
    manual={r["key"]:{v:r[v] for v in ("id","judge","grade","note","retell","translated")}
            for r in obs if "judge" in r}
    marian={r["key"]:r["marian"] for r in obs}
    assert len(manual)==12 and len(marian)==48
    rows,aggr=score(manual,marian)
    assert rows==obs and aggr==load(HERE/"confirm_summary.json")["results"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path)
    p.add_argument("--lang",choices=["ru","en"])
    p.add_argument("--weights",type=Path)
    p.add_argument("--score",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.lang:
        from research.semantic_s64.trial import translate
        translate(args.weights,args.target,args.lang,cases=cases)
    elif args.score:
        manual,marian,meta=read_mask(args.target)
        out,results=score(manual,marian)
        dump(HERE/"confirm_outputs.json",out)
        dump(HERE/"confirm_summary.json",dict(meta=meta,results=results))
    elif args.check:
        check()
    else:
        mask(args.target)
