"""Prespecified S18 threshold, memory and first-call audit on public negatives."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time
import tracemalloc
from unittest.mock import patch

import numpy as np

from wassermark import walsh_clock as wc
from wassermark.combined import CombinedReader,CombinedKey
from wassermark.prose_generate import vocabulary
from wassermark.score_powers import PowerLaw
from wassermark.wordcode import lexical_text

COUNTS = (8,16,24,32,63,64,100,128,160,192,256,320,384,500,512,768,1024,1536)
LEVELS = (.001,.01)
PROFILE = (128,500,1024,4096,4097,8192,16384)
SEED = 3643
HERE = Path(__file__).parent


def checked_data(path,tok):
    info = json.loads((HERE.parent/'sentence_payload/data.json').read_text())
    with path.open('rb') as f:
        digest = hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=info['full_sha256']:
        raise ValueError('unexpected full HC3 file')
    with path.open() as f:
        selected = [json.loads(next(f)) for _ in range(128)]
    def size(text):
        return len(tok.encode(lexical_text(text),add_special_tokens=False).ids)
    texts,probes,lengths = {},{},[]
    for name in info['groups']:
        texts[name] = [r[name] for r in selected]
        n = [size(t) for t in texts[name]]
        lengths.extend(n)
        wordcount = int(np.searchsorted(np.cumsum(n),4097))+1
        joined = ' '.join(texts[name][:wordcount])
        while size(joined)<=4096 and wordcount<len(selected):
            joined += ' '+texts[name][wordcount]
            wordcount += 1
        if size(joined)<=4096:
            raise ValueError('not enough tokens for long inputs')
        probes[name] = (joined,size(joined),wordcount)
    candidates = sorted(n for n in set(lengths) if n<=1536)
    picked = [candidates[j] for j in np.linspace(0,len(candidates)-1,min(len(candidates),24),dtype=int)]
    return texts,probes,picked,dict(digest=digest,lengths=picked,groups=info['groups'],
                                  n=len(lengths),minimum=min(lengths),maximum=max(lengths))


def profile(factory,n,repeats):
    s = round(float(wc.WEIGHTS.mean())*n+4*float(wc.WEIGHTS.std())*math.sqrt(n))
    cold,hot = [],[]
    after = None
    for _ in range(repeats):
        gc.collect()
        t = time.process_time_ns()
        law = factory()
        p = law.sf(n,s)
        cold.append((time.process_time_ns()-t)/1.e6)
        t = time.process_time_ns()
        for i in range(100):
            law.sf(n,s+i%7)
        hot.append((time.process_time_ns()-t)/100./1.e3)
        if after is not None and after!=p:
            raise AssertionError('cold run changed the output')
        after = p
        del law
    gc.collect()
    tracemalloc.start()
    law = factory()
    law.sf(n,s)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    if isinstance(law,PowerLaw):
        memory = law.cache_info()['bytes']
    else:
        memory = law.mass.nbytes+sum(q.nbytes for _,q in law.rows)
    return dict(n=n,score=s,tail=after,cold_ms=statistics.median(cold),all_cold_ms=cold,
                hot_us=statistics.median(hot),peak_traced=peak,cached_arrays=memory)


def critical(old,n,a):
    low,high = 0,n*int(wc.WEIGHTS.max())+1
    while low+1<high:
        mid = (low+high)//2
        if old.sf(n,mid)<=a:
            high = mid
        else:
            low = mid
    return high


def cutoffs(old,new,extra):
    small = sorted(set(COUNTS)|set(extra))
    records = []
    matches = certified = compared = 0
    worst = difference = 0.
    for n in sorted(set(small)|set(PROFILE)):
        out = {}
        for alpha in LEVELS:
            for bits in (8,16):
                for correction in (1,3,12):
                    level = alpha/((1<<bits)*correction)
                    k = new.critical(n,level)
                    lower = new.bounds(n,k-1)
                    upper = new.bounds(n,k)
                    certified += int(lower[0]>level>=upper[1])
                    if not lower[1]>level>=upper[1]:
                        raise AssertionError('invalid upper cutoff')
                    worst = max(worst,(upper[1]-upper[0])/level,(lower[1]-lower[0])/level)
                    if n in small:
                        compared += 1
                        matches += int(critical(old,n,level)==k)
                        delta = abs(old.sf(n,k)-upper[1])
                        difference = max(difference,delta/level)
                    out[f'{alpha}_{bits}_{correction}'] = k
        records.append(dict(n=n,scores=out))
    return dict(certified=certified,total=len(records)*12,compared=compared,matches=matches,
                max_width_in_cutoff_units=worst,max_diff_in_cutoff_units=difference,records=records)


@contextmanager
def local_reader(tok,law):
    # This process is isolated. The original implementation remains unmodified.
    wc.tail.cache_clear()
    try:
        with patch.object(wc,'LAW',law):
            yield CombinedReader(tok,CombinedKey.demo(SEED))
    finally:
        wc.tail.cache_clear()


def read(reader,text):
    observation = reader.evaluate(text)
    result = []
    for alpha in LEVELS:
        for rule in ('support','equal','any'):
            x = observation.decide(alpha,rule=rule)
            result.append((x.detected,x.bits,x.value,x.reason,x.channels))
    return result,observation.prose.p


def compatibility(tok,texts,old,new):
    tests = [t for group in texts.values() for t in group]
    with local_reader(tok,old) as reader:
        reference = [read(reader,t) for t in tests]
    with local_reader(tok,new) as reader:
        actual = [read(reader,t) for t in tests]
    same = active = 0
    max_diff = 0.
    for (x,p),(y,q) in zip(reference,actual,strict=True):
        same += sum(a==b for a,b in zip(x,y,strict=True))
        active += int(x[0][0])
        max_diff = max(max_diff,abs(p-q))
    return dict(inputs=len(tests),n=len(tests)*6,same=same,alpha_001=active,
                max_abs_prose_p=max_diff,cache=new.cache_info())


def full(tok,probes):
    out = {}
    for name,(text,n,parts) in probes.items():
        law = PowerLaw(wc.WEIGHTS)
        with local_reader(tok,law) as reader:
            tic = time.process_time_ns()
            result = reader.detect(text)
            cold = (time.process_time_ns()-tic)/1.e6
            tic = time.process_time_ns()
            if result!=reader.detect(text):
                raise AssertionError('changed result on a repeated long input')
            hot = (time.process_time_ns()-tic)/1.e6
        out[name] = dict(n=n,parts=parts,cold_ms=cold,hot_ms=hot,cache=law.cache_info())
    return out


def run(corpus,tokenizer,out):
    if len(os.sched_getaffinity(0))!=1:
        raise ValueError('pin the process to one CPU')
    tok = vocabulary(tokenizer)
    texts,probes,extra,source = checked_data(corpus,tok)
    info = next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                if s.startswith('model name'))
    source.update(cpu=info,python=platform.python_version(),numpy=np.__version__,key=SEED)
    print(source,flush=True)
    stats = dict(source=source,speed={})
    for n in PROFILE:
        d = stats['speed'][str(n)] = {}
        if n<=1024:
            d['original'] = profile(wc.ScoreLaw,n,3)
        d['powers'] = profile(lambda:PowerLaw(wc.WEIGHTS),n,5)
        if n<=1024:
            d['ratio'] = d['original']['cold_ms']/d['powers']['cold_ms']
        print('speed',n,round(d['powers']['cold_ms'],2),round(d.get('ratio',0.),2),flush=True)
    old,new = wc.ScoreLaw(),PowerLaw(wc.WEIGHTS)
    stats['cutoffs'] = cutoffs(old,new,extra)
    cut = stats['cutoffs']
    print('cutoffs',cut['certified'],cut['matches'],flush=True)
    stats['compatible'] = compatibility(tok,texts,old,new)
    comp = stats['compatible']
    print('agreement',comp,flush=True)
    stats['long'] = full(tok,probes)
    short = stats['speed']['500']
    passed = (cut['certified']==cut['total'] and cut['compared']==cut['matches']
              and comp['n']==comp['same'] and short['powers']['cold_ms']<50 and short['ratio']>=5
              and stats['speed']['4097']['powers']['cold_ms']<500
              and comp['cache']['bytes']<=16*1024**2)
    stats['numeric_gate'] = passed
    out.write_text(json.dumps(stats,allow_nan=False,indent=2)+'\n')
    print('timing and comparison gate',passed,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','tokenizer','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
