"""One-thread exact incremental replay on the R4 archive."""
from __future__ import annotations

import argparse
from copy import copy
from functools import partial
import hashlib
import json
from pathlib import Path
import platform
import resource
import tempfile
import time

import numpy as np

from research.certmark import native
from research.joint_payload.negative import load
from research.sender_check.evaluate import (
    ANSWERS, R4, REFERENCE, describe, require, summarize, texts, verified)
from wassermark.combined import CombinedKey, CombinedReader
from wassermark.sender_check import SenderCheck
from wassermark.sender_delta import FastSenderCheck
from wassermark.walsh_clock import LAW, tail
from wassermark.wordcode import words

SEED = 21002
METHODS = ("direct","cached_cpp","delta","combined","combined_delta")


def evaluate(r, ref, reader, engine, random):
    text = r["text"]
    t = time.process_time_ns()
    full = FastSenderCheck(reader)
    init = (time.process_time_ns()-t)/1.e6
    require(full.pinned,"replay requires pinned tokenizer")
    small = copy(full)
    small.r5 = None
    cached = SenderCheck(reader.prose, transform=partial(native.fast,engine))
    seen, costs = {},{}
    for idx in random.permutation(len(METHODS)):
        method = METHODS[idx]
        tail.cache_clear()
        t = time.process_time_ns()
        if method=="direct":
            got = [reader.prose.detect(s,alpha=.01) for s in texts(text)]
        elif method=="combined":
            got = [reader.evaluate(s) for s in texts(text)]
        elif method=="cached_cpp":
            got = cached.audit(text)
        elif method=="delta":
            got = small.audit(text)
        else:
            got = full.audit(text)
        costs[method] = (time.process_time_ns()-t)/1.e6
        seen[method] = got
    match = seen["combined_delta"]
    attempts = [match.original,*match.edits]
    require(seen["delta"]==seen["cached_cpp"],"delta and cached C++ decisions differ")
    require([t.prose for t in attempts]==seen["direct"],"S5 decisions differ")
    require([t.combined for t in attempts]==seen["combined"],"R5 decisions differ")
    summarize(r,match,ref)
    require(match.distinct_events*65792<=full.cache_bytes,"unexpected fallback")
    # Repeat outside the timer. Verify every event and all integer scores.
    small.verify = True
    require(seen["delta"]==small.audit(text),"verification mismatch")
    n = len(words(text))
    require(n>8,"verification count assumes at least eight words after deletion")
    return dict(model=r["model"],arm=r["arm"],question=r["question"],words=n,
                events=match.distinct_events,bytes=match.distinct_events*65792,
                checked=(n+1)*65792,init=init,ms=costs)


def run(tok,out):
    source = verified(R4/"answers.json",ANSWERS)
    ref = verified(R4/"evaluation.json",REFERENCE)["details"]
    require(len(source)==len(ref)==48,"incomplete R4")
    vocab = load(tok)
    readers = {r["key"]:CombinedReader(vocab,CombinedKey.demo(r["key"])) for r in source}
    random = np.random.default_rng(SEED)
    longest = max(len(readers[r["key"]].prose.local.ids(t)) for r in source for t in texts(r["text"]))
    LAW.sf(longest,1)
    records = []
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with tempfile.TemporaryDirectory() as tmp:
        engine = native.compile_walsh(tmp)
        for j,(r,b) in enumerate(zip(source,ref,strict=True)):
            require(hashlib.sha256(r["text"].encode()).hexdigest()==r["sha256"],"R4 text")
            records.append(evaluate(r,b,readers[r["key"]],engine,random))
            if j%8==7:
                print(j+1,"/48",flush=True)
    stats = {m:describe([r["ms"][m] for r in records]) for m in METHODS}
    speed = {}
    for a,b in (("direct","delta"),("cached_cpp","delta"),("combined","combined_delta")):
        speed[a+"/"+b] = describe([r["ms"][a]/r["ms"][b] for r in records])
    result = dict(source=ANSWERS,reference=REFERENCE,seed=SEED,warm_n=longest,
                  rss_before_kib=rss,rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  python=platform.python_version(),numpy=np.__version__,ms=stats,speed=speed,
                  words=describe([r["words"] for r in records]),
                  bytes=describe([r["bytes"] for r in records]),
                  init=describe([r["init"] for r in records]),
                  checked=sum(r["checked"] for r in records),
                  gate=speed["direct/delta"]["median"]>=5.,goal=stats["delta"]["median"]<=100.,
                  records=records)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(stats,speed,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tok",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
