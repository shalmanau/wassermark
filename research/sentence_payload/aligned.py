"""Recheck S9 and S9n at the original HC3 boundaries, with conditional counts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import binomtest

from .pilot import source, SEEDS, CASES, FROZEN, LENGTHS, ranks
from .restore import digest, NAMES
from wassermark.sentence_payload import WIDTHS, AlignedSentencePayload, segments
from wassermark.wordcode import MIN_WORDS, words


def one(c, data):
    n=len(data)
    valid = original = new = 0
    durations=[]
    bound=0.
    by_n=Counter()
    for text in data:
        start=time.process_time_ns()
        z=c.symbols(text)
        m=len(z)
        v=c.observation(z)
        obs=c.aligned(v,m)
        durations.append(time.process_time_ns()-start)
        base=c.read_vector(v)
        assert not obs.detected or (base.detected and (base.value,base.bits)==(obs.value,obs.bits))
        original+=base.detected
        new+=obs.detected
        valid+=c.supports(m)
        bound+=c.size(m)
        by_n[m]+=1
    assert n==6000
    p=binomtest(new,valid,c.alpha,alternative="greater").pvalue if valid else 1.
    return dict(n=n,valid=valid,original=original,new=new,
        conditional=new/valid if valid else None, mean_bound=bound/n,
        median_sentences=float(np.median(list(by_n.elements()))),
        bonferroni=min(1.,48*p),median_ms=float(np.median(durations)/1e6),
        p95_ms=float(np.percentile(durations,95)/1e6))


def run(corpus,old,out):
    info=json.loads(Path(__file__).with_name("data.json").read_bytes())
    assert digest(corpus)==info["full_sha256"] and digest(old)==info["data_sha256"]
    records=list(map(json.loads,corpus.open()))
    assert all(len(words(r[k]))>=MIN_WORDS for r in records for k in NAMES)
    assert all(len(segments(r[k]))==1 for r in map(json.loads,old.open()) for k in NAMES)
    src=source()
    table={"source":FROZEN,"control":info["full_sha256"]}
    for (mode,alpha),(d,D) in WIDTHS.items():
        name=f"{mode}-{alpha}"
        group=table[name]={}
        for seed in SEEDS:
            key=np.random.default_rng([72819,seed]).bytes(39)
            c=AlignedSentencePayload(key[:38], protection=mode, alpha=alpha)
            assert c.size(1)==0 and not c.supports(1)
            g=group[str(seed)]={"ranks":c.ranks,"stripped":0,
                    "written":sum(c.prepare(src).encode(v,bits=b) is not None for b,v in CASES)}
            for k in NAMES:
                g[k]=one(c,[r[k] for r in records])
            print(name,seed,[(g[k]["valid"],g[k]["original"],g[k]["new"]) for k in NAMES],flush=True)
        rng=np.random.default_rng(85401)
        results=[]
        for i in range(256):
            c=AlignedSentencePayload(rng.bytes(39)[:38],protection=mode,alpha=alpha)
            results.append([[int(c.supports(n)),2.**(a-d)*c.supports(n),2.**(b-D)*c.supports(n)]
                for n,(a,b) in zip(LENGTHS,ranks(c,src),strict=True)])
        group["mean_supported_byte_long"]=np.mean(results,axis=0).tolist()
    out.write_text(json.dumps(table,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","old","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
