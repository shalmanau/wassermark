"""Model-agnostic 16-bit control for one, two or eight CertMark chunks."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.special import gammaincc, gammainccinv

from research.certmark import channel, native, replay, speed, upstream as cm
from research.walsh_clock.replay import inputs, SEED, save, decode_prefix
from research.paired_prose.evaluate import forced
from wassermark.local_race import LocalRace
from wassermark.walsh_clock import LAW, tail
from wassermark.walsh_local import LocalClasses, WalshLocal
from wassermark.wordcode import lexical_text, words, MIN_WORDS

WIDTHS = (2,8,16)
ARMS = ('cert2','cert8','cert16','walsh')
LEVELS = (.01,.001)
TIMING_SEED = 81761
INDICES = tuple(range(4,20))


class ChunkWriter(channel.Writer):
    """The source processor selects the high chunk first; the context chooses its index."""
    def __init__(self,tok,mode,key,b,message,rng,prompt,*,synthetic_tail=False):
        if b not in WIDTHS:
            raise ValueError('unsupported chunk width')
        super().__init__(tok,mode,key,16,message,rng,prompt,synthetic_tail=synthetic_tail)
        self.b,self.c = cm.chunking(16,b)
        self.chunks = [(message>>(16-b*(j+1)))% (1<<b) for j in range(self.c)]

    def winner(self,addr,pos,candidates,masses):
        message = self.message
        self.message = self.chunks[cm.chunk_of(cm.ctx_seed(self.key,addr),self.c)]
        try:
            return super().winner(addr,pos,candidates,masses)
        finally:
            self.message = message


class ChunkReader:
    def __init__(self,key,b,engine):
        if b not in WIDTHS:
            raise ValueError('unknown width')
        self.key,self.engine = key,engine
        self.b,self.c = cm.chunking(16,b)
        m = np.arange(1<<b,dtype=np.uint64)
        self.messages = cm._mix((m+np.uint64(1))*cm._G2 ^ cm._SALT_MSG)

    def evaluate(self,ids,*,verify=False):
        pairs = list(channel.events(ids))
        k,n = len(self.messages),len(pairs)
        score = np.zeros((self.c,k),dtype=np.float64)
        count = np.zeros(self.c,dtype=np.int64)
        if n:
            contexts = np.array([c for c,t in pairs],dtype=np.uint64)
            tokens = np.array([t for c,t in pairs],dtype=np.uint64)
            base = np.full(n,cm.ctx_seed(self.key,()),dtype=np.uint64)
            with np.errstate(over='ignore'):
                for col in contexts.T:
                    base = cm._mix(base ^ ((col+np.uint64(1))*cm._G3))
            chunks = cm._mix(base ^ cm._SALT_CHUNK) % np.uint64(self.c)
            count = np.bincount(chunks.astype(int),minlength=self.c)
            step = 65536//k
            buff = np.empty((min(n,step),k),dtype=np.float64)
            for start in range(0,n,step):
                stop = min(n,start+step)
                t = tokens[start:stop]
                values = buff[:len(t)]
                self.engine(len(t),k,base[start:stop],t,self.messages,values)
                np.log1p(values,out=values)
                for j,v in zip(chunks[start:stop],values,strict=True):
                    score[j] -= v
        if verify:
            ref = cm.CertMarkDetector(None,16,self.key,h=3,chunk_bits=self.b)
            s,c = ref.scores_ids([ids])
            if not (np.array_equal(count,c) and
                    np.array_equal(score.view(np.uint64),s.view(np.uint64))):
                raise AssertionError('author scores differ')
        return score,count

    def read(self,tok,text,*,verify=False):
        terms = words(text)
        ids = tok.encode(' '.join(terms),add_special_tokens=False).ids
        score,n = self.evaluate(ids,verify=verify)
        return summarize(score,n,len(terms))


def summarize(score,n,nwords):
    c,k = score.shape
    if n.shape!=(c,) or k**c!=65536 or not np.isfinite(score).all():
        raise ValueError('wrong search space or non-finite score')
    v = score.argmax(axis=1)
    best = score[np.arange(c),v]
    tie = bool(np.any((score==best[:,None]).sum(axis=1)>1))
    value = sum(int(t)*k**(c-i-1) for i,t in enumerate(v))
    result = dict(guess=value,tie=tie,events=int(n.sum()),least=int(n.min()))
    if tie or n.min()==0 or nwords<MIN_WORDS:
        return dict(result,main=1.,author=1.,pooled=1.)
    worst = float(gammaincc(n,best).max())
    pooled = float(gammaincc(n.sum(),best.sum()))
    return dict(result,main=min(1.,c*k*worst),author=min(1.,c*(k-1)*worst),
                pooled=min(1.,65536*pooled))


def replay_one(tok,group,data,index,arm,engine):
    field,payload,rng,_ = map(np.random.default_rng,
                        np.random.SeedSequence([SEED,group,16,index]).spawn(4))
    key = field.bytes(32)
    k = int.from_bytes(key[:4],'little') & ((1<<31)-1)
    message = int(payload.integers(1<<16))
    current = LocalRace(tok,key)
    if arm=='walsh':
        cls = LocalClasses(tok)
        writer = WalshLocal(cls,key,bits=16,message=message).sampler(rng)
        reader = WalshLocal(cls,key,bits=16)
        def read(text):
            d = reader.detect(text)
            return dict(guess=d.guess,tie=d.tied!=1,main=d.p if d.tied==1 else 1.,
                        events=d.units,least=d.units)
    else:
        b = int(arm[4:])
        writer = ChunkWriter(tok,'words',k,b,message,rng,[1,2,3],synthetic_tail=True)
        reader = ChunkReader(k,b,engine)
        def read(text):
            return reader.read(tok,text,verify=True)
    pieces,_,_ = replay.generate(tok,data,writer)
    seen = {}
    for length in replay.LENGTHS:
        text,_ = decode_prefix(tok,pieces,length)
        edit = dict(forced(text,current))['forced_50']
        ids = current.ids(text)
        if (ids!=current.ids(lexical_text(text).upper().replace(' ','   ')) or
                len(current.ids(edit))==len(ids)):
            raise ValueError('retyping or forced edit mismatch')
        seen[str(length)] = dict(clean=read(text),forced=read(edit))
    return dict(index=index,message=message,views=seen)


def summary(rows):
    by_length = {}
    for length in map(str,replay.LENGTHS):
        results = by_length[length] = {}
        for tag in ('clean','forced'):
            trials = [r['views'][length][tag] for r in rows]
            truth = [r['message'] for r in rows]
            exact = [x['guess']==m for x,m in zip(trials,truth,strict=True)]
            d = results[tag] = dict(n=len(rows),top=sum(exact),ties=sum(x['tie'] for x in trials),
                errors=sum((x['guess']^m).bit_count() for x,m in zip(trials,truth,strict=True)),
                bits=16*len(rows),minimum=min(x['least'] for x in trials),
                median_per_min=float(np.median([x['least'] for x in trials])))
            for rule in ('main','author','pooled'):
                if rule not in trials[0]:
                    continue
                q = d[rule] = {}
                for alpha in LEVELS:
                    c = Counter()
                    for r,x,ok in zip(rows,trials,exact,strict=True):
                        before = r['views'][length]['clean']
                        start = before[rule]<=alpha and before['guess']==r['message']
                        accepted = x[rule]<=alpha
                        c.update(dict(right=int(accepted and ok),wrong=int(accepted and not ok),
                                      refusal=int(not accepted),started=int(start),
                                      retained=int(start and accepted and ok)))
                    q[str(alpha)] = c
    return by_length


def timings(tok,data,folder,engine,walsh):
    _,rows,digests,_ = speed.records(tok,data,folder)
    if digests!=json.loads(speed.R3_RESULTS.read_text())['inputs']:
        raise ValueError('R3 data differ')
    batch = [r for (f,a,i),r in rows.items() if a in ('plain','local','local8','local16')]
    if len(batch)!=48 or len(os.sched_getaffinity(0))!=1:
        raise ValueError('48 rows and one pinned CPU are required')
    tokenizer = speed.load(tok)
    rng = np.random.default_rng(TIMING_SEED)
    methods = {}
    for k in sorted({r['key'] for r in batch}):
        bench = speed.Bench(tokenizer,k,engine)
        methods[k] = {'walsh':lambda text,bench=bench:native.evaluate(bench,text,16,walsh)[1]}
        for b in WIDTHS:
            dec = ChunkReader(channel.domain(k,16),b,engine)
            methods[k]['cert'+str(b)] = lambda text,dec=dec:dec.read(tokenizer,text)
    results = [{a:[] for a in ARMS} for _ in batch]
    for m in next(iter(methods.values())).values():
        m('An ordinary example for checking the reading path with different inputs. '*4)
    for rep in range(10):
        for j in rng.permutation(len(batch)):
            r = batch[j]
            functions = methods[r['key']]
            for arm in rng.permutation(ARMS):
                tail.cache_clear()
                tic = time.process_time_ns()
                functions[arm](r['text'])
                results[j][str(arm)].append((time.process_time_ns()-tic)/1.e6)
        print('speed',rep+1,'of 10',flush=True)
    stats = {a:speed.stats([float(np.median(row[a])) for row in results]) for a in ARMS}
    return dict(r3=digests,repeats=10,seed=TIMING_SEED,ms=stats)


def prediction():
    out = {}
    for n in (64,96,128,160,256,320,512):
        out[n] = {}
        for b in WIDTHS:
            k,c = 1<<b,16//b
            out[n][b] = {str(a):float(gammainccinv(n//c,a/(k*c))/(n//c)-1) for a in LEVELS}
    return out


def evaluate(tokenizer,trace,extended,data,folder,out):
    groups,checks = inputs(tokenizer,trace,extended)
    tok = speed.load(tokenizer)
    results = dict(sha256=checks,author=channel.check_source(),indices=INDICES,seed=SEED,
                   target_excess=prediction(),groups={})
    LAW.sf(700,700)
    with tempfile.TemporaryDirectory() as tmp:
        engine = speed.compile_cpp(tmp)
        f = native.compile_walsh(tmp)
        all_rows = {a:[] for a in ARMS}
        for j,(group,items) in enumerate(groups):
            by_arm = results['groups'][group] = {}
            for arm in ARMS:
                rows = [replay_one(tok,j,items,i,arm,engine) for i in INDICES]
                by_arm[arm] = summary(rows)
                all_rows[arm].extend(rows)
                save(out,results)
                print(group,arm,'ok',flush=True)
        results['total'] = {a:summary(batch) for a,batch in all_rows.items()}
        timing = results['speed'] = timings(tokenizer,data,folder,engine,f)
    t = timing['ms']
    results['general_speed_claim'] = all(t[a]['median_ms']>=t['walsh']['median_ms']
                                         for a in ('cert2','cert8'))
    checks = results['eligible'] = {}
    for a in ARMS[:-1]:
        ok = t[a]['median_ms']<t['walsh']['median_ms']
        for view in ('clean','forced'):
            def at(u):
                return results['total'][u]['320'][view]['main']['0.01']
            ok &= (at(a)['right']>=at('walsh')['right']-4 and at(a)['wrong']<=1)
        checks[a] = ok
    save(out,results)
    print(t,checks)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer','trace','extended','data','folder','out'):
        p.add_argument(name,type=Path)
    evaluate(**vars(p.parse_args()))
