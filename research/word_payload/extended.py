"""Mechanically verify two-word-edit protection on the same frozen S7 inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from .pilot import SEEDS, CASES, source, modifications
from wassermark.word_payload import WordPayload
from wassermark.wordcode import words


def more(text,seed):
    yield from modifications(text,seed)
    v=words(text)
    for n in (3,4):
        rng=np.random.default_rng([9471,seed,n])
        for _ in range(64):
            z=v.copy()
            for j,i in enumerate(rng.choice(len(v),size=n,replace=False)):
                z[i]=['новое','явление','научный','исследование'][j]
            yield str(n),' '.join(z)


def profile(protection, seed, rows):
    key=np.random.default_rng([72819,seed]).bytes(39)
    start=time.process_time()
    r=WordPayload(key,protection=protection)
    init=time.process_time()-start
    prefixes=[]
    for n in (6,9,12,16,21):
        prep=r.prepare([p for sentence in rows[:n] for p in sentence])
        prefixes.append(dict(sentences=n, byte=prep.rank(8), pair=prep.rank(16)))
    available=[]
    for bits, values in [(0,[None]), (8,range(256)), (16,range(65536))]:
        reachable=sum(prep.solve(v,bits=bits) is not None for v in values)
        available.append(reachable)
    correct=Counter()
    counts={}
    times=[]
    reached=[]
    for bits,value in CASES:
        ans=prep.encode(value,bits=bits)
        if ans is None:
            continue
        reached.append([bits,value])
        for cat,text in more(ans.text,seed):
            t=time.process_time_ns()
            v=r.decode(text)
            times.append((time.process_time_ns()-t)/1e6)
            verdict='silent' if not v.detected else 'right' if (v.bits,v.value)==(bits,value) else 'wrong'
            counts.setdefault(cat, Counter())[verdict]+=1
            if cat in ('3','4'):
                continue
            if verdict=='wrong' or (verdict=='silent' and (cat!='two' or protection!='guard')):
                raise AssertionError('unsafe editorial code')
            correct[v.distance]+=1
    return dict(seed=seed, mode=protection, size=r.false_alarm, widths=[r.short,r.long],
                init=init, syndromes=[len(r.byte.repair),len(r.pair.repair)], prefixes=prefixes,
                available=available, reached=reached, counts=counts, distances=correct,
                read_median_ms=float(np.median(times)) if times else None)


def run(out):
    rows=source()
    table=[]
    for mode in ('guard','two'):
        for seed in SEEDS:
            z=profile(mode,seed,rows)
            table.append(z)
            print(mode,seed,z['available'],z['counts'].get('two'),flush=True)
    out.write_text(json.dumps(table,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))
