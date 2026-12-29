"""Both fresh and replayed structured negatives. Test all endpoints before counting."""
import argparse
from pathlib import Path
import time
import json
import numpy as np
from scipy.stats import binomtest

from wassermark.joint_reader import JointKey
from wassermark.relation_reader import RoutedReader
from wassermark.prose_generate import vocabulary
from .controls import KEYS,SAMPLE,corpus,ALPHAS
from .screen import run as positives

NEW=(632829,632831,632833)


def check(tok,out):
    vocab=vocabulary(tok)
    rows=[]
    for seed,keys in ((632825,KEYS),(632827,NEW)):
        for n in (8,10):
            data=list(corpus(n,seed))
            for key in keys:
                reader=RoutedReader(vocab,JointKey.demo(key))
                reader.detect(data[0])
                times=[]
                k=0
                for text in data:
                    start=time.process_time_ns()
                    scores=reader.evaluate(text)
                    received=[scores.decide(a) for a in ALPHAS]
                    times.append((time.process_time_ns()-start)/1e6)
                    assert 0<scores.costs.game<=.001
                    strict=reader.game.decode(text,alpha=.001)
                    assert all((d.detected,d.bits,d.value)==(strict.detected,strict.bits,strict.value)
                               for d in received)
                    k+=strict.detected
                assert len(times)==SAMPLE
                ci=list(binomtest(k,SAMPLE).proportion_ci())
                adjusted=[min(1.,12*binomtest(k,SAMPLE,a,alternative='greater').pvalue)
                          for a in ALPHAS]
                t=np.percentile(times,[50,95]).tolist()
                rows.append(dict(corpus=seed,animals=n,key=key,n=SAMPLE,detected=k,interval=ci,
                                 adjusted=adjusted,times_ms=t))
                print(n,key,k,t,flush=True)
                out.write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tok',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--positive',action='store_true')
    a=p.parse_args()
    if a.positive:
        positives(a.tok,a.out,RoutedReader)
    else:
        check(a.tok,a.out)
