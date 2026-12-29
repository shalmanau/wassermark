"""Reproduce S29 text and address checks with S31-F4 cyclic positions."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np

from research.geo import trial
from wassermark import cities as c,balanced_cities as b


def all_pairs(mode,reader_class=b.BalancedReader):
    base=reader_class(c.CityKey.demo(trial.KEYS[0]))
    words=c.TABLES[mode][2]
    distinct=set()
    for slot in range(words):
        val=slot if mode else None
        visible=base.encode(8*mode,val)
        hit=base.read(visible)
        assert hit.detected and (hit.bits,hit.value)==(mode*8,val)
        for i,j in combinations(sorted(visible),2):
            z=i*c.COUNT+j
            assert z not in distinct
            distinct.add(z)
            left,right=base.inverse[i],base.inverse[j]
            assert base.inverse_pair(mode,left,right)==base.inverse_pair(mode,right,left)==slot
    assert len(distinct)==6*words
    return dict(words=words,pairs=len(distinct))


def edits(text,places,mode,j):
    """Same character spans and replacement rule as research.geo.trial."""
    yield "original",text
    yield "typed"," ".join(c.TOKENS.findall(text.upper()))
    data=c.vocabulary()[0]
    n,s,*_=c.TABLES[mode]
    origin=c.OFFSETS[mode]
    north=origin+(places[0]-origin+1)%n
    south=origin+n+(places[2]-origin-n+1)%s
    variants=[data[north]["names"][j],data[south]["names"][j],("time","Zeit","час")[j]]
    for token in c.TOKENS.finditer(text):
        left,right=text[:token.start()],text[token.end():]
        yield "del",left+right
        for word in variants:
            yield "sub",left+word+right
            yield "ins",left+word+" "+text[token.start():]
    for word in variants:
        yield "ins",text+" "+word


def replacements(places):
    for pos,former in enumerate(places):
        intact=places[:pos]+places[pos+1:]
        yield "erased",intact
        for new in range(c.COUNT):
            if new!=former:
                yield "changed",(*intact,new)
    for new in range(c.COUNT):
        if new not in places:
            yield "added",(*places,new)


def stress(seed,mode,reader_class=b.BalancedReader):
    width=8*mode
    key=c.CityKey.demo(seed)
    reader=reader_class(key)
    counts=Counter()
    timings=[]
    for i,value in enumerate(trial.corpus(seed,width)):
        places=reader.encode(width,value)
        if i in (0,1,2,11):
            for op,changed in replacements(places):
                counts[op+"_"+trial.classify(reader.read(changed),width,value)]+=1
        for j,lang in enumerate(c.LANGS):
            text=reader.write(width,value,lang=lang)
            for op,edited in edits(text,places,mode,j):
                start=time.process_time_ns()
                hit=reader.detect(edited)
                timings.append((time.process_time_ns()-start)/1e6)
                counts[op+"_"+trial.classify(hit,width,value)]+=1
    return dict(seed=seed,width=width,counts=counts,ms=np.percentile(timings,[50,95,99]).round(6).tolist())


if __name__=="__main__":
    data=dict(verify=[all_pairs(j) for j in range(3)],rows=[])
    print("verified",data["verify"],flush=True)
    ref=json.loads((Path(__file__).parents[1]/"geo/trial.json").read_bytes())["records"]
    for seed in trial.KEYS:
        for j in (0,1,2):
            row=stress(seed,j)
            reference=next(z for z in ref if z["seed"]==seed and z["width"]==row["width"])
            same_counts=(reference["counts"]==row["counts"])
            assert same_counts and not reference["failures"]
            print(seed,j,sum(row["counts"].values()),row["ms"],flush=True)
            data["rows"].append(row)
            Path(sys.argv[1]).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
