"""One-core comparison with exact CertMark reference scores on the 48 R3 texts."""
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

from research.certmark import channel, upstream as cm
from research.certmark.evaluate import R3_RESULTS
from research.grounded_prose.blind import records
from research.joint_payload.negative import load
from research.walsh_clock.r2s import secret
from wassermark.prose_payload import ProsePayload, select
from wassermark.walsh_clock import Decoding, LAW, tail
from wassermark.wordcode import MIN_WORDS, words

METHODS = ('author','constant','numpy','native','walsh')
MODES = (8,16,'joint')
FLAGS = ('-std=c++17','-O3','-march=native','-ffp-contract=off','-fPIC','-shared')
SEED = 81743


def compile_cpp(folder):
    """Compile our public CPU implementation outside the source tree."""
    compiler = shutil.which('g++')
    if not compiler:
        raise RuntimeError('g++ required for the native comparison')
    target = Path(folder).resolve()/'uniforms.so'
    subprocess.run([compiler,*FLAGS,str(Path(__file__).with_name('uniforms.cpp')),
                    '-o',str(target)],check=True)
    lib = ctypes.CDLL(str(target))
    vector = np.ctypeslib.ndpointer(np.uint64,ndim=1,flags=('C_CONTIGUOUS','ALIGNED'))
    mat = np.ctypeslib.ndpointer(np.float64,ndim=2,flags=('C_CONTIGUOUS','ALIGNED','WRITEABLE'))
    lib.certmark_fill.argtypes = [ctypes.c_size_t,ctypes.c_size_t,vector,vector,vector,mat]
    lib.certmark_fill.restype = None
    return lib.certmark_fill


def vector_scores(reader,ids,native=None):
    """Single model-agnostic chunk. The same scores as CertMarkDetector.scores_ids."""
    if reader.count:
        raise ValueError('only the author h-gram policy is supported')
    pairs = list(channel.events(ids))
    n,k = len(pairs),len(reader.m)
    score = np.zeros(k,dtype=np.float64)
    if not n:
        return score,n
    contexts = np.array([c for c,t in pairs],dtype=np.uint64)
    tokens = np.array([t for c,t in pairs],dtype=np.uint64)
    base = np.full(n,cm.ctx_seed(reader.key,()),dtype=np.uint64)
    with np.errstate(over='ignore'):
        for col in contexts.T:
            base = cm._mix(base ^ ((col+np.uint64(1))*cm._G3))
    # Limit the score scratch space to 512 KiB, independent of text length.
    step = max(1,65536//k)
    if native is not None:
        buffer = np.empty((min(n,step),k),dtype=np.float64)
    for start in range(0,n,step):
        stop = min(n,start+step)
        b,t = base[start:stop],tokens[start:stop]
        if native is None:
            values = -cm.uniforms(cm._mix(b[:,None] ^ reader.m),t[:,None])
        else:
            values = buffer[:len(b)]
            native(len(b),k,b,t,reader.m,values)
        # Preserve log1p, summation order and dtype of the author program.
        np.log1p(values,out=values)
        for v in values:
            score -= v
    return score,n


class Bench:
    """Precompute keys and constants only. All readers take an ordinary string."""
    def __init__(self,tok,key,native):
        self.native = native
        self.s5 = ProsePayload(tok,secret(key))
        self.readers = {b:channel.Reader(channel.domain(key,b),b) for b in channel.WIDTHS}

    def read(self,text,method,mode):
        if mode not in MODES or method not in METHODS:
            raise ValueError('unknown channel')
        if method=='walsh':
            if mode=='joint':
                return {},self.s5.detect(text,alpha=.01)
            d = self.s5.encoders[mode].detect(text)
            return {},(d,d.guess if d.tied==1 and d.p<=.01 else None)
        terms = words(text)
        if len(terms)<MIN_WORDS:
            raise ValueError('the fixed R3 comparison requires complete texts')
        local = self.s5.local
        ids = local.tok.encode(' '.join(terms),add_special_tokens=False).ids
        candidates,raw = {},{}
        if mode=='joint':
            total = -math.fsum(math.log1p(-local.uniform(a,i))
                               for a,i in zip(local.addresses(ids),ids,strict=True))
            n = len(ids)
            candidates[0] = Decoding(0,float(gammaincc(n,total)),1,n,n)
        for b in channel.WIDTHS if mode=='joint' else (mode,):
            reader = self.readers[b]
            if method=='author':
                score,n = reader.upstream(ids)
            elif method=='constant':
                score,n = reader.scores(ids)
            else:
                score,n = vector_scores(reader,ids,self.native if method=='native' else None)
            raw[b] = score,n
            candidates[b] = channel.summarize(score,n,len(terms)).decision
        if mode=='joint':
            return raw,select(candidates,alpha=.01)
        d = candidates[mode]
        return raw,(d,d.guess if d.tied==1 and d.p<=.01 else None)


def check(values):
    raw,z = values['author']
    checked = 0
    for m in METHODS:
        if m in ('author','walsh'):
            continue
        scores,r = values[m]
        if r!=z or set(scores)!=set(raw):
            raise AssertionError('different detector result')
        for b,(v,n) in raw.items():
            w,count = scores[b]
            if not (n==count and w.dtype==v.dtype and w.shape==v.shape and
                    np.array_equal(v.view(np.uint64),w.view(np.uint64))):
                raise AssertionError(f'{m}, {b} bits: score mismatch')
            checked += len(w)
    return checked


def measure(bench,text,rng):
    elapsed,compared = {},0
    for mode in [MODES[i] for i in rng.permutation(len(MODES))]:
        results,times = {},{}
        for method in rng.permutation(METHODS):
            # No p-value cache may carry answer-specific state into the next call.
            tail.cache_clear()
            tic = time.process_time_ns()
            output = bench.read(text,method,mode)
            times[str(method)] = (time.process_time_ns()-tic)/1.e6
            results[str(method)] = output
        compared += check(results)
        elapsed[str(mode)] = times
    return elapsed,compared


def stats(times):
    return {'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),
            'total_ms':float(sum(times))}


def run(tok,data,folder,out):
    expected = json.loads(R3_RESULTS.read_text())
    _,rows,digests,_ = records(tok,data,folder)
    if digests!=expected['inputs']:
        raise ValueError('different R3 data')
    batch = [r for (f,a,i),r in rows.items() if a in ('plain','local','local8','local16')]
    if len(batch)!=48 or len(os.sched_getaffinity(0))!=1:
        raise ValueError('48 R3 documents and a single pinned CPU are required')
    source = channel.check_source()
    tokenizer = load(tok)
    rng = np.random.default_rng(SEED)
    by_row,checked = [],0
    LAW.sf(700,700)
    with tempfile.TemporaryDirectory() as tmp:
        native = compile_cpp(tmp)
        instances = {k:Bench(tokenizer,k,native) for k in sorted({r['key'] for r in batch})}
        warmup = 'An ordinary example for checking the reading path with different inputs. '*4
        measure(next(iter(instances.values())),warmup,rng)
        for j in rng.permutation(len(batch)):
            r = batch[j]
            timing,n = measure(instances[r['key']],r['text'],rng)
            by_row.append({'index':int(j),'times_ms':timing})
            checked += n
            if len(by_row)%8==0:
                print(len(by_row),'of 48, compared float64 entries',checked,flush=True)
    groups = {}
    for mode in map(str,MODES):
        entries = {m:stats([x['times_ms'][mode][m] for x in by_row]) for m in METHODS}
        fastest = min(METHODS[:-1],key=lambda m:entries[m]['median_ms'])
        ratio = entries[fastest]['median_ms']/entries['walsh']['median_ms']
        groups[mode] = dict(methods=entries,fastest_cert=fastest,ratio=ratio)
        print(mode,fastest,round(ratio,2),{m:round(v['median_ms'],3) for m,v in entries.items()})
    info = next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                if s.startswith('model name'))
    compiler = subprocess.check_output(['g++','--version'],text=True).splitlines()[0]
    meta = dict(cpu=info,cores=1,numpy=np.__version__,python=platform.python_version(),
                compiler=compiler,flags=FLAGS,random_order=SEED,author_sha256=source,
                timing='single process CPU ms, one call per (sample, method, mode)')
    result = dict(inputs=digests,meta=meta,checked=checked,rows=by_row,groups=groups,
                  gate_fivefold_16=groups['16']['ratio']>=5)
    out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tok','data','folder','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
