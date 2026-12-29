"""Private two-T4 runner for CertRaw and CertWords with the R3 profile."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
import torch
import transformers

from research.certmark.channel import Writer, check_source, domain
from research.grounded_prose import generate as r3
from research.walsh_clock import r2s
from wassermark.wordcode import lexical_text

ARMS = ('raw8','raw16','words8','words16')


def request(i, row, arm):
    if arm not in ARMS:
        raise ValueError('unknown control')
    method = 'raw' if arm.startswith('raw') else 'words'
    bits = int(arm[len(method):])
    q = r3.request(i,row,'local'+str(bits))
    return dict(q,arm=arm,channel=method,parameter=domain(q['key'],bits))


def requests(data):
    r3.requests(data)  # same SHA-256, size and identities
    questions = [json.loads(s) for s in data.read_text().splitlines()]
    return [request(i,row,arm) for i,row in enumerate(questions)
            for arm in np.random.default_rng([55641,i]).permutation(ARMS).tolist()]


def split_requests(data):
    """Preserve R3 prompts, seeds and relative order, including full 16-bit values."""
    return [dict(q,chunk_bits=8) for q in requests(data) if q['bits']==16]


class Trial(r2s.Trial):
    """Reuse R2/R3's exact top-k distribution, timing and forward callback."""

    def __init__(self, tok, q, prompt):
        self.local = True  # R2 interface: always pass the actual generated left prefix
        generator = np.random.default_rng(q['seed'])
        if 'chunk_bits' in q:
            from research.certmark.chunk import ChunkWriter
            if (q['bits'],q['chunk_bits'])!=(16,8):
                raise ValueError('active split control requires two bytes')
            self.writer = ChunkWriter(tok,q['channel'],q['parameter'],8,q['payload'],generator,prompt)
        else:
            self.writer = Writer(tok,q['channel'],q['parameter'],q['bits'],q['payload'],generator,prompt)
        self.entropy = self.seconds = 0.
        self.forwards = self.decisions = self.no_neighbor = self.off_prefix = 0


def sample(net,q,prompt,limit,temp):
    trial = Trial(net.tokenizer,q,prompt)
    policy = r3.Temperature(trial,temp)
    generate = r2s.base.ar if net.family == 'ar' else r2s.base.fast
    r2s.base.sync(net.device)
    start = time.perf_counter()
    ids = generate(net,prompt,policy,limit)
    r2s.base.sync(net.device)
    seconds = time.perf_counter()-start
    text = net.tokenizer.decode(ids).strip()
    if '\ufffd' in text and len(ids)<limit:
        raise ValueError('invalid characters')
    display = text.rstrip('\ufffd')
    w = trial.writer
    canonical = w.ids(display)
    if canonical != w.ids(lexical_text(display).upper().replace(' ','   ')):
        raise ValueError('retyping mismatch')
    if w.off_prefix != trial.off_prefix:
        raise ValueError('inconsistent hidden-slot count')
    if w.skipped+w.off_prefix+w.repeated+len(w.raced) != trial.decisions:
        raise ValueError('missing or duplicate choice')
    meta = {k:v for k,v in q.items() if k not in ('prompt','system')}
    return dict(meta,model=net.family,prompt_tokens=len(prompt),ids=ids,tokens=len(ids),
                capped=len(ids)==limit,text=display,incomplete_utf8=display!=text,
                seconds=seconds,sampler=policy.seconds,forwards=trial.forwards,decisions=trial.decisions,
                entropy=trial.entropy/max(trial.decisions,1),raced=len(w.raced),aligned=w.matches(canonical),
                aligned_native=w.matches(ids) if q['channel']=='raw' else None,
                single=w.single,skipped=w.skipped,repeated=w.repeated,off_prefix=w.off_prefix)


def one_model(family,jobs,models,out,devices,meta,start):
    for d in devices:
        torch.cuda.reset_peak_memory_stats(d)
    net,bridge,details = r3.load(models,family,devices)
    meta['models'][family] = details
    r3.save(out/'run.json',meta)
    tok = net.tokenizer
    prompts = [r3.initial(tok,q) for q in jobs]
    limit,temp = meta['limit'],meta['temp']
    details['widths'] = [r2s.prompt_width(x,limit,net.model.config.max_position_embeddings)
                         for x in prompts]
    warm = dict(r2s.base.WARMUP,answer='Heat.')
    probe = r3.initial(tok,r3.request(0,warm,'plain'))
    details['cache'] = r3.cache_check(net,probe[:64],devices)
    pre = time.perf_counter()
    for arm in dict.fromkeys(q['arm'] for q in jobs):
        q = request(0,warm,arm)
        if 'chunk_bits' in jobs[0]:
            q['chunk_bits'] = jobs[0]['chunk_bits']
        q['seed'] = 40001
        sample(net,q,probe,8,temp)
    details['warm_s'] = time.perf_counter()-pre
    for d in devices:
        torch.cuda.reset_peak_memory_stats(d)
    before,n_calls = bridge.calls,0
    with (out/(family+'.jsonl')).open('x') as stream:
        for i,(job,prompt) in enumerate(zip(jobs,prompts,strict=True),1):
            record = sample(net,job,prompt,limit,temp)
            n_calls += record['forwards']
            if bridge.calls != before+n_calls:
                raise RuntimeError('wrong number of forward calls')
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
            stream.flush()
            details.update(n=i,devices=r3.statistics(devices),forwards=n_calls,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            meta['elapsed_s'] = time.perf_counter()-start
            r3.save(out/'run.json',meta)
            print(family,i,'of',len(jobs),round(meta['elapsed_s'],1),flush=True)


def evaluate(data,models,out,*,two_bytes=False):
    if transformers.__version__ != '4.57.6' or torch.cuda.device_count() < 2:
        raise RuntimeError('requires two GPUs with Transformers 4.57.6')
    jobs = split_requests(data) if two_bytes else requests(data)
    start = time.perf_counter()
    out.mkdir(exist_ok=True,parents=True)
    devices = [torch.device('cuda:0'),torch.device('cuda:1')]
    experiment = 'CertMark2x8-R3' if two_bytes else 'CertMark-R3'
    meta = dict(experiment=experiment,data=r3.DATA,counts=Counter(r['arm'] for r in jobs),
                author_sha256=check_source(),python=platform.python_version(),torch=torch.__version__,
                transformers=transformers.__version__,numpy=np.__version__,temp=.75,top=r2s.base.TOP,
                threshold=r2s.base.THRESHOLD,subblock=r2s.base.SUBBLOCK,limit=384,dtype='float16',
                initial=r3.statistics(devices),models={})
    r3.save(out/'run.json',meta)
    torch.manual_seed(67200)
    for family in r3.MODELS:
        one_model(family,jobs,models,out,devices,meta,start)
        gc.collect()
        for d in devices:
            torch.cuda.synchronize(d)
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
        cleared = r3.statistics(devices)
        meta['models'][family]['cleared'] = cleared
        r3.save(out/'run.json',meta)
        if max(x['allocated'] for x in cleared)>2**30:
            raise RuntimeError('large live tensors')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data','models','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--two-bytes',action='store_true')
    evaluate(**vars(p.parse_args()))
