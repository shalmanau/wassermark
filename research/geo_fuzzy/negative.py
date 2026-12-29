"""Public weighted-list null law and fixed-key HC3 controls."""
from collections import Counter
import json
from itertools import combinations
from math import comb
from pathlib import Path
import resource
import sys
import time

import numpy as np

from research.combined.negative import groups
from wassermark import cities as c
from wassermark import geo_fuzzy as f
from wassermark.daylight_reader import cues,words


SEEDS=(632021,632029,632041)
LEVELS=(.001,.01)


def check_full():
    n,s,m,_=c.TABLES[0]
    assert n==48 and s==24 and m==1
    total=comb(n,2)*comb(s,2)
    assert total==311328
    rng=np.random.default_rng(632011)
    patterns=dict(
        few=([32,19]+[0]*46,[32,24]+[0]*22),
        ties=([32,32,27,17,17,17]+[0]*42,[27,27,27,8,8,8]+[0]*18),
        same=([32]*48,[32]*24),
        dense=tuple(rng.integers(1,33,size=k).tolist() for k in (n,s)),
        sparse=tuple(rng.choice([0]*7+[32,27,18,16,15,12],size=k).tolist() for k in (n,s)))
    result={}
    for name,(a,b) in patterns.items():
        tail=f.score_tail(n,s,list(filter(bool,a)),list(filter(bool,b)))
        counter=Counter()
        for first in combinations(a,2):
            for second in combinations(b,2):
                v=first+second
                if sum(t>0 for t in v)>=3:
                    counter[sum(v)]+=1
        assert tail[0]==counter.total()
        assert all(tail[k]==sum(r for i,r in counter.items() if i>=k) for k in range(len(tail)))
        summary=result[name]=dict(total=total,supported=counter.total(),levels={})
        for den in (100,1000,300,3000):
            count=sum(r for i,r in counter.items() if den*tail[i]<=total)
            assert den*count<=total
            summary["levels"][den]=dict(count=count,rate=count/total)
    return result


def shared(text):
    exact=c.extract(text)
    if c.public(exact) is not None:
        return exact,None
    terms={t for t in c.TOKENS.findall(c.normalize(text)) if len(t)>=4}
    return exact,f.pool(terms,"weighted")


def proposed(reader,exact,votes):
    if votes is None:
        x=reader.read(exact,alpha=.01)
        return [x] if x.detected else []
    modes=f.widths(exact)
    return [h for j in modes for h in f.options(reader,j,votes,len(modes))]


def profile(samples):
    return np.percentile(samples,[50,95]).tolist()


def run(folder,out):
    tests=check_full()
    print("verified exact law",flush=True)
    t0=time.process_time_ns()
    f.index()
    cold=(time.process_time_ns()-t0)/1e6
    readers={key:c.CityReader(c.CityKey.demo(key)) for key in SEEDS}
    instances,pub,priv=[],[],[]
    for name,pairs in groups(folder):
        tags=Counter()
        counts={key:{str(a):Counter() for a in LEVELS} for key in SEEDS}
        for j,(_,text) in enumerate(pairs[:500]):
            t0=time.process_time_ns()
            exact,votes=shared(text)
            pub.append((time.process_time_ns()-t0)/1e6)
            v=len(words(text)&cues())
            tags.update(dict(total=1,two=int(v>=2),eight=int(v>=8),
                             exact_route=int(votes is None),names=int(bool(exact))))
            for key,reader in readers.items():
                t0=time.process_time_ns()
                hits=proposed(reader,exact,votes)
                priv.append((time.process_time_ns()-t0)/1e6)
                for alpha in LEVELS:
                    allowed=[h for h in hits if h.p<=alpha]
                    raw=reader.read(exact,alpha=alpha)
                    single=len(allowed)==1
                    counts[key][str(alpha)].update(dict(n=1,exact=int(raw.detected),any=int(bool(allowed)),
                        weighted=int(single),conflict=int(len(allowed)>1),two=int(single and v>=2),
                        eight=int(single and v>=8)))
                    if j<8:
                        direct=f.FuzzyReader(reader).detect(text,alpha=alpha)
                        assert direct.detected==single
                        if single:
                            assert direct==allowed[0]
        print(name,tags,flush=True)
        instances.append(dict(group=name,conditions=tags,readers=counts))
    assert len(instances)==4 and len(pub)==2000 and len(priv)==6000
    totals={str(a):sum((row["readers"][k][str(a)] for row in instances for k in SEEDS),Counter())
            for a in LEVELS}
    data=dict(tests=tests,seeds=SEEDS,groups=instances,totals=totals,
              alert=any(totals[str(a)]["weighted"]>2*a*len(priv) for a in LEVELS),
              cold_ms=cold,public_ms=profile(pub),private_ms=profile(priv),
              rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(totals,data["public_ms"],data["private_ms"],flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
