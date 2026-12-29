"""Prespecified engineering repeat: identical 48 strings and both native kernels."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

import numpy as np
from scipy.special import gammaincc

from research.certmark import speed
from wassermark.prose_payload import select
from wassermark.walsh_clock import Decoding, LAW, SIGNED, decide, scores, tail
from wassermark.walsh_local import cell
from wassermark.wordcode import MIN_WORDS, words

SEED, REPEATS = 81749,10
METHODS = ('cert_native','s5_numpy','s5_native')
SPECTRUM = np.ascontiguousarray(SIGNED,dtype=np.int64)
if SPECTRUM.shape!=(32,32) or np.abs(SPECTRUM).max()>65536:
    raise ValueError('unsupported symbol table')


def compile_walsh(directory):
    title = Path(directory).resolve()/'walsh.so'
    compiler = shutil.which('g++')
    if not compiler:
        raise RuntimeError('GNU C++ required')
    subprocess.run([compiler,*speed.FLAGS,str(Path(__file__).with_name('walsh.cpp')),
                    '-o',str(title)],check=True)
    lib = ctypes.CDLL(str(title))
    table = np.ctypeslib.ndpointer
    flags = ('C_CONTIGUOUS','ALIGNED')
    lib.walsh_scores.argtypes = [ctypes.c_size_t,ctypes.c_uint,
        table(np.uint16,ndim=1,flags=flags),table(np.uint16,ndim=2,flags=flags),
        table(np.int64,ndim=2,shape=(32,32),flags=flags),
        table(np.int64,ndim=1,flags=flags+('WRITEABLE',))]
    lib.walsh_scores.restype = ctypes.c_int
    return lib.walsh_scores


def fast(engine,symbols,rows,bits):
    n = len(symbols)
    if bits not in (8,16) or symbols.shape!=(n,) or rows.shape!=(n,5):
        raise ValueError('wrong dimensions')
    if symbols.dtype!=np.uint16 or rows.dtype!=np.uint16:
        raise TypeError('uint16 tables are required')
    out = np.zeros(1<<bits,dtype=np.int64)
    if engine(n,bits,np.ascontiguousarray(symbols),np.ascontiguousarray(rows),SPECTRUM,out):
        raise ValueError('invalid symbol or address')
    return out


def evaluate(bench,text,mode,engine=None):
    """Same preparation as ProsePayload.candidates or WalshLocal.detect."""
    enc = bench.s5
    terms = words(text)
    if len(terms)<MIN_WORDS:
        raise ValueError('R3 full texts required')
    raw,candidates = {},{}
    if mode=='joint':
        ids = enc.local.tok.encode(' '.join(terms),add_special_tokens=False).ids
        events = list(zip(enc.local.addresses(ids),ids,strict=True))
        n = len(events)
        total = -math.fsum(math.log1p(-enc.local.uniform(a,i)) for a,i in events)
        candidates[0] = Decoding(0,float(gammaincc(n,total)),1,n,n)
        hist = {cell(a,i):1 for a,i in events}
        if len(hist)!=n:
            raise ValueError('ambiguous address')
    else:
        hist = enc.classes.histogram(text)
    for b in (8,16) if mode=='joint' else (mode,):
        syms,labels = enc.encoders[b].tables(hist)
        v = scores(syms,labels,b) if engine is None else fast(engine,syms,labels,b)
        raw[b] = v
        candidates[b] = decide(v,units=len(syms),types=len(hist),count_words=len(terms))
    if mode=='joint':
        return raw,select(candidates,alpha=.01)
    d = candidates[mode]
    return raw,(d,d.guess if d.tied==1 and d.p<=.01 else None)


def measure(bench,text,engine,rng,*,reference=False):
    results,checked = {},0
    for mode in [speed.MODES[i] for i in rng.permutation(3)]:
        answers = {}
        elapsed = results[str(mode)] = {}
        for m in rng.permutation(METHODS):
            tail.cache_clear()
            tic = time.process_time_ns()
            if m=='cert_native':
                observed = bench.read(text,'native',mode)
            else:
                observed = evaluate(bench,text,mode,engine if m=='s5_native' else None)
            elapsed[str(m)] = (time.process_time_ns()-tic)/1.e6
            answers[str(m)] = observed
        x,z = answers['s5_numpy']
        y,d = answers['s5_native']
        if z!=d or set(x)!=set(y):
            raise AssertionError('different decision')
        if reference and z!=bench.read(text,'walsh',mode)[1]:
            raise AssertionError('different reference decision')
        for b,v in x.items():
            if not np.array_equal(v,y[b]):
                raise AssertionError('different scores')
            checked += len(v)
    return results,checked


def summarize(rows):
    groups = {}
    for mode in map(str,speed.MODES):
        stats = {m:speed.stats([r['ms'][mode][m] for r in rows]) for m in METHODS}
        orig = stats['cert_native']['median_ms']
        new = stats['s5_native']['median_ms']
        groups[mode] = dict(methods=stats,ratio=orig/new,
                            ratio_numpy=orig/stats['s5_numpy']['median_ms'],
                            native_wins=sum(r['ms'][mode]['cert_native']>
                                            r['ms'][mode]['s5_native'] for r in rows))
    return groups


def run(tok,data,folder,out):
    expected = json.loads(speed.R3_RESULTS.read_text())
    _,rows,digests,_ = speed.records(tok,data,folder)
    if digests!=expected['inputs']:
        raise ValueError('different R3 run')
    batch = [r for (f,a,i),r in rows.items() if a in ('plain','local','local8','local16')]
    if len(batch)!=48 or len(os.sched_getaffinity(0))!=1:
        raise ValueError('requires 48 R3 texts and a single pinned CPU')
    tok = speed.load(tok)
    source = speed.channel.check_source()
    LAW.sf(700,700)
    rng = np.random.default_rng(SEED)
    values,checked = [[] for _ in batch],0
    with tempfile.TemporaryDirectory() as tmp:
        native = speed.compile_cpp(tmp)
        f = compile_walsh(tmp)
        instances = {k:speed.Bench(tok,k,native) for k in sorted({r['key'] for r in batch})}
        warmup = 'An ordinary example for checking the reading path with different inputs. '*4
        measure(next(iter(instances.values())),warmup,f,rng,reference=True)
        for rep in range(REPEATS):
            for j in rng.permutation(len(batch)):
                r = batch[j]
                t,n = measure(instances[r['key']],r['text'],f,rng,reference=rep==0)
                checked += n
                values[j].append(t)
            print(rep+1,'of',REPEATS,checked,'int64 entries',flush=True)
    medians = []
    for j,trials in enumerate(values):
        by_mode = {mode:{m:float(np.median([r[mode][m] for r in trials]))
                         for m in METHODS} for mode in map(str,speed.MODES)}
        medians.append(dict(index=j,ms=by_mode))
    groups = summarize(medians)
    repeats = [summarize([dict(ms=v[k]) for v in values]) for k in range(REPEATS)]
    info = next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                if s.startswith('model name'))
    compiler = subprocess.check_output(['g++','--version'],text=True).splitlines()[0]
    meta = dict(cpu=info,cores=1,numpy=np.__version__,python=platform.python_version(),
                compiler=compiler,flags=speed.FLAGS,repeats=REPEATS,random_order=SEED,
                author_sha256=source,timing='CPU ms, median of ten calls per text')
    result = dict(inputs=digests,meta=meta,checked=checked,rows=medians,groups=groups,
                  by_repetition=repeats,goal_fivefold_16=groups['16']['ratio']>=5)
    out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    for m,summary in groups.items():
        print(m,{k:round(d['median_ms'],3) for k,d in summary['methods'].items()},
              round(summary['ratio'],3))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tok','data','folder','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
