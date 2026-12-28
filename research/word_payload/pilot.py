"""Reproducible, hand-authored S7 benchmark. This is not a language model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from wassermark.word_payload import BinaryBasis, WordPayload, Pair, PROFILES, Read
from wassermark.wordcode import words

SKY = Path(__file__).with_name('sky.json')
FROZEN = '0b6d3919a234c7fcc6ee29fbf87317cc03d66849257195ee0d266af27170ed1f'
SEEDS = (2027,2039,2053)
CASES = ((0,None), (8,0), (8,7), (8,42), (8,255), (16,0), (16,256), (16,2026), (16,65535))
SYNONYMS = (('кажется','выглядит'),('выглядит','кажется'),('ярко','сильно'),('цвет','оттенок'))


def source():
    body = SKY.read_bytes()
    if hashlib.sha256(body).hexdigest() != FROZEN:
        raise ValueError('frozen example was edited')
    return [[Pair(*p) for p in sentence] for sentence in json.loads(body)]


def reader(alpha, seed):
    return WordPayload(np.random.default_rng([72819,seed]).bytes(37), alpha=alpha)


class Simple:
    """A marker with no error-correcting redundancy on the exact same colors."""
    def __init__(self, prep):
        r = self.reader = prep.reader
        self.short, self.long = (16,24) if r.alpha == .01 else (19,27)
        self.mass = 257/2**self.short+65536/2**self.long
        self.prep = prep
        self.bases = {}
        for w in (self.short,self.long):
            a = BinaryBasis()
            for j,c in enumerate(prep.columns):
                a.add(c & ((1 << w)-1), j)
            self.bases[w] = a

    def solve(self, value, bits):
        if bits == 16:
            center, width = (value << 1) | 1, self.long
        else:
            center, width = 0 if value is None else (value+1) << 1, self.short
        target = (center ^ self.reader._offset ^ self.prep.start) & ((1 << width)-1)
        rest, choices = self.bases[width].reduce(target)
        return None if rest else choices

    def decode(self,text):
        r = self.reader
        v = (r.vector(text) ^ r._offset)
        if v & 1:
            i = (v & ((1 << self.long)-1)) >> 1
            if i < 65536:
                return Read(True,i,16,self.mass,0,'payload')
        else:
            i = (v & ((1 << self.short)-1)) >> 1
            if i <= 256:
                return Read(True,i-1 if i else None,8 if i else 0,self.mass,0,
                            'payload' if i else 'presence')
        return Read(False,None,0,1.,None,'outside')


def modifications(text, seed):
    v = words(text)
    yield 'typed', '   '.join(v).upper()
    for a,b in SYNONYMS:
        if a in v:
            i = v.index(a)
            yield 'synonym', ' '.join(v[:i]+[b]+v[i+1:])
            break
    else:
        raise ValueError('missing natural edit')
    w = 'наэлектризованный'
    for i in range(len(v)+1):
        yield 'insert',' '.join(v[:i]+[w]+v[i:])
        if i < len(v):
            yield 'sub',' '.join(v[:i]+[w]+v[i+1:])
            yield 'drop',' '.join(v[:i]+v[i+1:])
    rng = np.random.default_rng([9471,seed])
    for _ in range(64):
        i,j = rng.choice(len(v),size=2,replace=False)
        z = v.copy()
        z[i],z[j] = 'новое','явление'
        yield 'two',' '.join(z)


def profile(alpha, seed, rows, out_dir):
    r = reader(alpha,seed)
    prefixes = []
    for n in (6,9,12,16,21):
        parts = [p for sentence in rows[:n] for p in sentence]
        start = time.process_time_ns()
        prep = r.prepare(parts)
        bound = 1e-6*(time.process_time_ns()-start)
        prefixes.append(dict(sentences=n, pairs=sum(p.first!=p.other for p in parts),
                        words=len(words(prep.render(0))), byte=prep.rank(8), pair=prep.rank(16),
                        expected=[2.**(prep.rank(8)-r.short), 2.**(prep.rank(16)-r.long)],
                        prepare_ms=bound))
    rng = np.random.default_rng([72819,seed,77])
    ntargets = []
    for bits, values in [(0,[None]), (8,range(256)), (16,range(65536))]:
        reachable = sum(prep.solve(v,bits=bits) is not None for v in values)
        ntargets.append(reachable)
    control = Simple(prep)
    random_hits = sum(r.decode(prep.render(int.from_bytes(rng.bytes(16),'little')
                                   & ((1 << len(parts))-1))).detected for _ in range(256))
    assert len(parts)<=128
    out = dict(alpha=alpha, seed=seed, prefixes=prefixes, available=ntargets, random_hits=random_hits)
    for name in ['s7','simple']:
        s7 = name=='s7'
        decode = r.decode if s7 else control.decode
        counts = {}
        examples=[]
        times=[]
        for bits,value in CASES:
            start=time.process_time_ns()
            if s7:
                result = prep.encode(value, bits=bits)
                if result is None:
                    continue
                text = result.text
                changed = len(result.changed)
            else:
                mask = control.solve(value,bits)
                if mask is None:
                    continue
                text = prep.render(mask)
                changed = mask.bit_count()
            write_ms=1.e-6*(time.process_time_ns()-start)
            rec = decode(text)
            assert rec.detected and rec.bits==bits and rec.value==value
            examples.append(dict(bits=bits,value=value,words=len(words(text)),changed=changed,
                      write_ms=write_ms, text_sha256=hashlib.sha256(text.encode()).hexdigest()))
            if out_dir and s7:
                (out_dir/f'{alpha}-{seed}-{bits}-{value}.txt').write_text(text+'\n')
            for category,z in modifications(text,seed):
                start=time.process_time_ns()
                rec=decode(z)
                times.append(1.e-6*(time.process_time_ns()-start))
                verdict='silent' if not rec.detected else 'right' if (rec.bits,rec.value)==(bits,value) else 'wrong'
                counts.setdefault(category, Counter())[verdict]+=1
                if s7 and category!='two' and verdict!='right':
                    raise AssertionError('certified recovery failure')
        out[name] = dict(size=r.false_alarm if s7 else control.mass, counts=counts, examples=examples,
                read_median_ms=float(np.median(times)),read_p95_ms=float(np.percentile(times,95)))
    return out


def run(out, out_dir=None):
    if out_dir:
        out_dir.mkdir(exist_ok=True,parents=True)
    stats=[]
    rows=source()
    for alpha in PROFILES:
        for seed in SEEDS:
            z=profile(alpha,seed,rows,out_dir)
            stats.append(z)
            print(alpha,seed,z['available'],z['s7']['counts']['two'],flush=True)
    out.write_text(json.dumps(dict(sky_sha256=FROZEN,results=stats),indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--out-dir',type=Path)
    run(**vars(p.parse_args()))
