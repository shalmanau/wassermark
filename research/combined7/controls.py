"""Artificial but structurally eligible, fully written negative relation games."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import binomtest
from wassermark.joint_reader import JointKey
from wassermark.relation_reader import RelationReader
from wassermark.relation_payload import edges,extract,render
from wassermark.prose_generate import vocabulary

KEYS=(632817,632821,632823)
SAMPLE=6000
ALPHAS=(.001,.01)


def corpus(n,seed=632825):
    rng=np.random.default_rng([seed,n])
    d=3 if n==8 else 4
    for _ in range(SAMPLE):
        plain=tuple(tuple(map(int,rng.permutation(n))) for _ in range(d))
        text=render(plain)
        assert extract(text)==(n,edges(plain))
        yield text


def run(tokenizer,out):
    all_rows=[]
    tok=vocabulary(tokenizer)
    for n in (8,10):
        for seed in KEYS:
            reader=RelationReader(tok,JointKey.demo(seed))
            reader.detect(next(corpus(n)))
            timings=[]
            counts={str(a):Counter() for a in ALPHAS}
            for i,text in enumerate(corpus(n),1):
                t=time.process_time_ns()
                scores=reader.evaluate(text)
                issued={a:scores.decide(a) for a in ALPHAS}
                timings.append((time.process_time_ns()-t)/1e6)
                strict=reader.game.decode(text,alpha=.001)
                for a,d in issued.items():
                    c=counts[str(a)]
                    c["n"]+=1
                    c["game"]+=strict.detected
                    c["joint"]+=d.detected
                    c["conflict"]+=d.reason=="conflict"
                    c["prose"]+=scores.prose.p<=a
                    c["joint_prose"]+="prose" in d.channels
                if i%1000==0:
                    print("n",n,seed,i,"joint",counts["0.001"]["joint"],counts["0.01"]["joint"],flush=True)
            for a in ALPHAS:
                c=counts[str(a)]
                k=c["joint"]
                ci=binomtest(k,SAMPLE).proportion_ci()
                p=min(1.,12*binomtest(k,SAMPLE,a,alternative="greater").pvalue)
                all_rows.append(dict(animals=n,seed=seed,alpha=a,**dict(c),interval=list(ci),
                         adjusted=p,times_ms=np.percentile(timings,[50,95]).tolist()))
            out.write_text(json.dumps(all_rows,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
