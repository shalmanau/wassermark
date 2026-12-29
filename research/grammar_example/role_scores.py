"""Measure public structural filters without changing signal or translation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from . import role_pairs as pairs,role_check as rc
from .hy_blind import MODELS,translations
from .hy_tasks import exercises,reader,data
from .pilot import fixed_file,HERE,LANG
from .evaluate import verdict


def one(text,parser,lang,sender,target):
    code=sender.detect(text)
    state=verdict(code,target,True)
    accepted=state=="correct"
    grammar=rc.controlled(text,lang)
    parsed=parser.accepts(text)
    return dict(raw=accepted,ordered=accepted and rc.order(text),
                syntax=accepted and grammar,ud=accepted and parsed,
                hybrid=accepted and (grammar or parsed),state=state)


def run(models):
    result={}
    rows=exercises()
    output=translations()
    for j,lang in enumerate(LANG):
        start=time.process_time()
        parser=rc.Parser(models,lang)
        loaded=time.process_time()
        records=[]
        group={case:Counter() for case in pairs.ALL+MODELS}
        for r in rows:
            if not r["issued"]:
                continue
            i=r["id"]
            candidates=pairs.pairs(r["candidates"][r["choice"]],lang,i//3%3)
            assert candidates["source"]==r[lang]
            for m in MODELS:
                # The language under test is the output, not the source.
                candidates[m]=output[m][2*i+1-j]
            sender=reader(i)
            for case,text in candidates.items():
                flags=one(text,parser,lang,sender,data(i))
                records.append(dict(id=i,case=case,**flags))
                group[case].update({k:int(v) for k,v in flags.items() if k!="state"})
        n=sum(r["issued"] for r in rows)
        checks={case:group[case]["hybrid"]/n>= (.8 if case=="source" else .65)
                for case in pairs.POSITIVE}
        checks.update({case:group[case]["hybrid"]/n<=.1 for case in pairs.NEGATIVE})
        checks.update({m:group[m]["hybrid"]/n>=.6 for m in MODELS})
        print(lang,"n",n,"load",loaded-start,"CPU",time.process_time()-loaded)
        result[lang]=dict(n=n,summary={k:dict(v) for k,v in group.items()},
                          passed=all(checks.values()),checks=checks,records=records)
        del parser
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models",type=Path)
    result=run(ap.parse_args().models)
    fixed_file(HERE/"role_scores.json",result)
    for name,r in result.items():
        print(name,r["checks"])
        for k,v in r["summary"].items():
            print(k,*v.values())
