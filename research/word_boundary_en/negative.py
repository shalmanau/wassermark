"""Retokenize each full document at every independent study key."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import binomtest
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.prose_generate import vocabulary
from research.combined.negative import groups
from research.word_heads.trial import LEVELS

from .workload import KEYS


def run(folder,vocab,out):
    tok=vocabulary(vocab)
    readers={k:TrackReader(TrackRace(tok,np.random.default_rng([8,k]).bytes(32)),mode="rim1") for k in KEYS}
    summary=[]
    for group,docs in groups(folder):
        if not group.startswith("en-"):
            continue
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
                           ci=list(binomtest(k,n).proportion_ci()),adjusted=min(1.,12*p),
                           ms=np.percentile(calls,[50,95,99]).tolist())
                summary.append(entry)
                print(group,key,level,k,entry["adjusted"],flush=True)
            out.write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
