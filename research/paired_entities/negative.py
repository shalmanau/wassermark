"""Twenty-four thousand real controls plus a uniform in-domain negative challenge."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import binomtest

from wassermark import entities as e
from research.combined.negative import groups

SEEDS=(632141,632143,632149)
HERE=Path(__file__).parent
ADJUST=len(SEEDS)*2*6


def uniform():
    g=np.random.default_rng(632151)
    for _ in range(12_000):
        rows=tuple(zip(*(g.choice(e.Q,2,replace=False).tolist() for _ in range(3)),strict=True))
        (name,city,item),(_,_,extra)=e.terms(rows)
        yield e.story(rows),f"{name} in {city} is considering two options, {item} and {extra}."


def measure(named,texts,readers):
    times=[]
    ctr={k:Counter() for k in readers}
    distribution=Counter()
    for txt in texts:
        tic=time.process_time_ns()
        facts=e.extract(txt)
        sizes=tuple(map(len,facts))
        best=sum(min(s,2) for s in sizes)
        distribution[best]+=1
        for k,r in readers.items():
            hit=r.from_sets(facts,alpha=.01)
            if hit.detected:
                ctr[k]["0.01"]+=1
                ctr[k]["0.001"]+=hit.p<=.001
        times.append((time.process_time_ns()-tic)/1.e6)
    n=len(times)
    checks=[]
    for seed,counts in ctr.items():
        for level in (.001,.01):
            count=counts[str(level)]
            result=binomtest(count,n,level)
            adj=min(1.,ADJUST*binomtest(count,n,level,alternative="greater").pvalue)
            checks.append(dict(seed=seed,n=n,alpha=level,count=count,ci=list(result.proportion_ci()),
                               adjusted=adj))
    print(named,dict(distribution),[c["count"] for c in checks],flush=True)
    return dict(name=named,n=n,checks=checks,types=distribution,
                extraction_plus_three_ms=np.percentile(times,[50,95]).tolist())


def run(src):
    readers={k:e.Reader(e.key(k)) for k in SEEDS}
    paired=list(uniform())
    rows=[measure(label,(t[i] for t in paired),readers) for i,label in enumerate(("all","four"))]
    for group,docs in groups(src):
        rows.append(measure(group,(t[0] for t in docs),readers))
    return dict(negative=rows,adjust=ADJUST)


if __name__=="__main__":
    table=run(Path(sys.argv[1]))
    (HERE/"negative.json").write_text(json.dumps(table,indent=2)+"\n")
