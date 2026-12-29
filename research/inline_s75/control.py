"""Aggregate controls only. Never write corpus text, token sequences or word labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
from statistics import mean, pstdev
from time import process_time

import numpy as np

from research.prose_topics.measure import sample
from wassermark.wordcode import words
from .reader import demo_shift
from .stream import PROFILES, Stream, donor

SEEDS = range(75101,75133)
NAMES = ("clean","substitution","insertion","deletion")


def score_changes(table,i,seq):
    pos = (37*i+7)%len(seq)
    repl = donor(seq,pos)
    assert repl!=seq[pos]
    rank = table.score(seq)
    return (rank,rank+table.substitution(seq,pos,repl),rank+table.insertion(seq,pos,repl),
            rank+table.removal(seq,pos))


def shift_moments(ranks,p,width,z):
    # For each point, shifts from -r through width-1-r inclusive are accepted.
    r = np.asarray(ranks,dtype=np.int64)
    lo = (-r)%p
    hi = (width-r)%p
    changes = np.bincount(lo,minlength=p)-np.bincount(hi,minlength=p)
    counts = np.cumsum(changes)+np.count_nonzero(hi<lo)
    assert int(counts.sum())==len(r)*width
    return int(counts[z]),int(counts@counts)


def measure(texts):
    n = len(texts)
    result = {pr.name:{name:[] for name in NAMES} for pr in PROFILES}
    for seed in SEEDS:
        table = Stream(seed)
        source = [score_changes(table,i,seq) for i,seq in enumerate(texts)]
        del table
        for pr in PROFILES:
            z = demo_shift(seed,pr.p)
            for name,ranks in zip(NAMES,zip(*source),strict=True):
                values = [x%pr.p for x in ranks]
                result[pr.name][name].append(shift_moments(values,pr.p,pr.width,z))
    summary = {}
    for pr in PROFILES:
        summary[pr.name] = {}
        for name,stats in result[pr.name].items():
            counts,squares = zip(*stats)
            variance = mean(squares)/(pr.p*n*n) - (pr.width/pr.p)**2
            summary[pr.name][name] = dict(mean=mean(counts)/n,spread=pstdev(counts)/n,
                minim=min(counts),maxim=max(counts),rms_shift=max(0.,variance)**0.5)
    return dict(n=n,seeds=list(SEEDS),raw=result,summary=summary)


def public(home,name,excluded):
    for idx,t in sample(home,name,size=1000+len(excluded)):
        if idx not in excluded:
            yield tuple(words(t))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source","screen","out"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    start = process_time()
    skipped = {r["index"] for r in json.loads(args.screen.read_text())["documents"]
               if r["source"]=="gazeta"}
    report = {}
    for name in ("danet","gazeta"):
        texts = list(public(args.source,name,skipped if name=="gazeta" else set()))[:1000]
        report[name] = measure(texts)
        print(name,len(texts),report[name]["summary"]["all"],flush=True)
    report.update(cpu=round(process_time()-start,3),max_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.out.write_text(json.dumps(report,separators=(",",":"))+"\n")
