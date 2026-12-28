"""False alarms on the exact same 24k B6 documents across 3 fixed keys."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import binomtest
from tokenizers import Tokenizer

from wassermark.prose_payload import ProsePayload, select
from research.walsh_clock.answers import TOKENIZER
from research.walsh_clock.r2s import KEYS, secret

ALPHAS=(.01,.001)


def load(tok):
    assert hashlib.sha256(tok.read_bytes()).hexdigest()==TOKENIZER
    return Tokenizer.from_file(str(tok))


def run(corpus,tok,out,smoke=False):
    meta=json.loads((Path(__file__).parents[1]/"false_positive/data.json").read_bytes())
    raw=corpus.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==meta["data_sha256"]
    records=list(map(json.loads,raw.splitlines()))
    if smoke:
        records=records[:64]
    tokenizer=load(tok)
    table={"data":meta["data_sha256"],"keys":KEYS,"groups":[]}
    for key in KEYS:
        reader=ProsePayload(tokenizer,secret(key))
        for group in meta["groups"]:
            times=[]
            counts={str(a):Counter() for a in ALPHAS}
            for r in records:
                start=time.process_time_ns()
                scores=reader.candidates(r[group])
                decisions=[select(scores,alpha=a) for a in ALPHAS]
                times.append((time.process_time_ns()-start)/1e6)
                for a,d in zip(ALPHAS, decisions, strict=True):
                    if d.detected:
                        counts[str(a)][d.bits]+=1
            g=dict(key=key,group=group,n=len(records),median_ms=float(np.median(times)),
                   p95_ms=float(np.percentile(times,95)))
            if smoke:
                print(key,group,len(times),round(g["median_ms"],3),round(g["p95_ms"],3),flush=True)
                continue
            for a in ALPHAS:
                n=len(records)
                hits=counts[str(a)].total()
                pv=binomtest(hits,n,a,alternative="greater").pvalue
                g[str(a)]=dict(hits=hits,width=counts[str(a)],
                    interval=list(binomtest(hits,n).proportion_ci()),bonferroni=min(1.,24*pv))
            table["groups"].append(g)
            print(key,group,counts,round(g["p95_ms"],3),flush=True)
    if not smoke:
        out.write_text(json.dumps(table,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","tok","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--smoke",action="store_true")
    run(**vars(p.parse_args()))
