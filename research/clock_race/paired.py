"""T1-F head-to-head AR and Fast generation. Use B5a decoding, no reranking."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.special import softmax
import torch

from research.clock_race.controls import AdjacentRace,KGW
from research.paired_prose.run import (ar, fast, sync, prompt, SYSTEM, TEMP, TOP, LIMIT, KEY,
                                       THRESHOLD, SUBBLOCK, FROZEN, WARMUP)
from wassermark.clock_race import Classes, ClockRace, ClockSampler
from wassermark.projected_race import weighted_choice
from wassermark.qwen25 import Qwen25, PAD, START, END
from wassermark.wordcode import lexical_text

ARMS=('plain','kgw','clockmark','hist')


def secret(key):
    return np.random.default_rng([8,key]).bytes(32)


class Trial:
    def __init__(self,arm,seed,tape,kgw):
        if arm not in ARMS:
            raise ValueError('invalid trial')
        self.rng=np.random.default_rng(seed)
        self.arm,self.kgw=arm,kgw
        self.race=ClockRace(tape[0],tape[1])
        self.writer=ClockSampler(self.race,self.rng)
        self.pair=AdjacentRace(tape[1],self.rng)
        self.forwards=self.decisions=self.no_neighbor=self.off_prefix=0
        self.seconds=self.entropy=0.

    def draw(self, scores, position, prefix):
        start=time.perf_counter()
        if len(prefix)!=position:
            raise ValueError('prefix length')
        self.decisions+=1
        self.off_prefix+=any(t>=PAD for t in prefix)
        prev=prefix[-1] if prefix and prefix[-1]<PAD else None
        self.no_neighbor+=int(bool(prefix) and prev is None)
        values=scores[:END+1].float().clone()
        values[START]=-torch.inf
        values.div_(TEMP)
        if self.arm=='kgw':
            self.kgw.bias(values,prev)
        logits,ids=values.topk(TOP)
        vals=logits.cpu().numpy().astype(float)
        tokens=ids.tolist()
        if not np.isfinite(vals).all():
            raise ValueError('non-finite scores')
        prob=softmax(vals)
        self.entropy-=float(prob@np.log(np.maximum(prob,1e-300)))
        if self.arm=='hist':
            t=self.writer.draw(prob,tokens)
        elif self.arm=='clockmark':
            t=self.pair.draw(prob,tokens,prev)
        else:
            t=tokens[weighted_choice(prob,self.rng)]
        self.seconds+=time.perf_counter()-start
        return int(t)

    def forward_done(self,device):
        self.forwards+=1
        sync(device)


def generate(net,row,arm,seed,tape,kgw,key=KEY,limit=LIMIT,*,system=SYSTEM):
    trial=Trial(arm,seed,tape,kgw)
    initial=prompt(net.tokenizer,row,system)
    sync(net.device)
    start=time.perf_counter()
    ids=(ar if net.family=='ar' else fast)(net,initial,trial,limit)
    sync(net.device)
    seconds=time.perf_counter()-start
    text=net.tokenizer.decode(ids).strip()
    if '\ufffd' in text and len(ids)<limit:
        raise ValueError('encoding error')
    display=text.rstrip('\ufffd')
    actual=trial.writer.counts
    canonical=trial.race.classes.histogram(display)
    if canonical!=trial.race.classes.histogram(lexical_text(display).upper().replace(' ','   ')):
        raise AssertionError('lexical retyping mismatch')
    return dict(model=net.family,source=row['source'],arm=arm,key=key,seed=seed,
             seconds=seconds,sampler=trial.seconds,forwards=trial.forwards,
             decisions=trial.decisions,unavailable=trial.no_neighbor,off_prefix=trial.off_prefix,
             entropy=trial.entropy/max(trial.decisions,1),
             raced=actual.total() if arm=='hist' else trial.pair.sampler.counts.total(),
             aligned=(actual & canonical).total() if arm=='hist' else None,
             prompt_tokens=len(initial),tokens=len(ids),capped=len(ids)==limit,
             incomplete_utf8=display!=text,ids=ids,text=display)


def run(data,models,out,device):
    import transformers
    from research.qwen.q2 import fetch
    if hashlib.sha256(data.read_bytes()).hexdigest()!=FROZEN:
        raise ValueError('different input')
    rows=[json.loads(line) for line in data.read_text().splitlines()]
    out.mkdir(exist_ok=True,parents=True)
    metadata=dict(data=FROZEN,python=platform.python_version(),torch=torch.__version__,
                  transformers=transformers.__version__,numpy=np.__version__,temp=TEMP,limit=LIMIT,
                  top=TOP,threshold=THRESHOLD,subblock=SUBBLOCK,system=SYSTEM,
                  gpu=torch.cuda.get_device_name(device) if device.startswith('cuda') else None,models={})
    torch.manual_seed(58000)
    for family,name in [('ar','Qwen2.5-1.5B-Instruct'),('fast','Fast_dLLM_v2_1.5B')]:
        net=Qwen25.load(fetch(models,name),device=device)
        assert family==net.family
        tape=(Classes(net.tokenizer),secret(KEY))
        kgw=KGW(KEY)
        for arm in ARMS:
            generate(net,WARMUP,arm,40001,tape,kgw,limit=8)
        if device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(device)
        count=0
        with (out/(family+'.jsonl')).open('x') as stream:
            for i,row in enumerate(rows):
                for arm in np.random.default_rng(9071+i).permutation(ARMS).tolist():
                    record=generate(net,row,arm,58000+i,tape,kgw)
                    stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                    stream.flush()
                    count+=1
                print(family,i+1,'of',len(rows),'completed',count,'answers',flush=True)
        metadata['models'][family]=dict(name=name,n=count,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else None)
        (out/'run.json').write_text(json.dumps(metadata,indent=2)+'\n')
        del net,tape,kgw
        gc.collect()
        if device.startswith('cuda'):
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['data','models','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--device',default='cuda')
    run(**vars(p.parse_args()))
