"""Retokenize each full document at every independent study key."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import binomtest
from wassermark.word_heads import HeadReader
from wassermark.local_race import LocalRace
from wassermark.prose_generate import vocabulary
from research.combined.negative import groups
from .trial import LEVELS

KEYS=(634701,634703,634709)


def run(folder,vocab,out):
    tok=vocabulary(vocab)
    readers={k:HeadReader(LocalRace(tok,np.random.default_rng([8,k]).bytes(32))) for k in KEYS}
    summary=[]
    for group,docs in groups(folder):
        for key,r in readers.items():
            raw=[]
            calls=[]
            r.detect(docs[0][0])
            for text,_ in docs:
                tic=time.process_time_ns()
                raw.append(r.detect(text))
                calls.append((time.process_time_ns()-tic)/1.e6)
            for level in LEVELS:
                k=sum(p<=level for p in raw)
                n=len(raw)
                p=binomtest(k,n,level,alternative="greater").pvalue
                entry=dict(group=group,key=key,level=level,k=k,n=n,
                           ci=list(binomtest(k,n).proportion_ci()),adjusted=min(1.,24*p),
                           ms=np.percentile(calls,[50,95,99]).tolist())
                summary.append(entry)
                print(group,key,level,k,entry["adjusted"],flush=True)
            out.write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
