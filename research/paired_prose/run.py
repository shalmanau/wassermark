"""One private, fixed pilot on actual Qwen2.5 and Fast-dLLM v2 weights."""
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

from wassermark.local_race import LocalRace
from wassermark.projected_race import ProjectedRace, compete, weighted_choice
from wassermark.projector import QwenProjector
from wassermark.prose_token import _unigram
from wassermark.qwen25 import Qwen25, chat_text, padding_plan, visible, END, PAD, START, MASK, BLOCK
from wassermark.wordcode import lexical_text


SYSTEM = ('Answer the question in five to seven clear English sentences in one paragraph. '
          'Base your explanation only on the supplied reference. Give the direct answer first. '
          'Avoid repetition, lists, and unnecessary detail. Do not copy entire sentences.')
FROZEN = 'cd5b0c7acefe3995ed3184957db98b5b5024de43a066713903b8d6f940ba1c19'
ARMS = ['plain','raw','unigram','absolute','local']
TEMP = .85
TOP = 64
LIMIT = 192
THRESHOLD = .90
KEY = 3011
SUBBLOCK = 8
WARMUP = {'source': 'warmup', 'prompt': 'Why does ice melt?', 'support': 'Heat can melt ice.'}


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)


def prompt(tokenizer,row,system=SYSTEM):
    user = 'Question: '+row['prompt']+'\nReference: '+row['support']
    return tokenizer.encode(chat_text(user, system),add_special_tokens=False).ids


def reader(tokenizer, arm, key):
    cls=LocalRace if arm=='local' else ProjectedRace
    return cls(tokenizer,np.random.default_rng([8,key]).bytes(32))


class Sampler:
    """One trajectory. No sharing visited cells between different responses."""
    def __init__(self, race, arm, seed, green=None):
        if arm not in ARMS or (arm=='unigram' and green is None):
            raise ValueError('bad treatment')
        self.reader,self.arm,self.green=race,arm,green
        self.project=QwenProjector(race)
        self.rng=np.random.default_rng(seed)
        self.used=set()
        self.raced={}
        self.seconds=0.
        self.forwards=self.decisions=self.unavailable=0
        self.selected=0
        self.entropy=0.

    def draw(self, scores, position, prefix):
        self.decisions+=1
        start=time.perf_counter()
        values=scores[:END+1].float().clone()
        values[START]=-torch.inf
        values.div_(TEMP)
        if self.arm=='unigram':
            values[:PAD].add_(self.green,alpha=2.)
        logits,ids=values.topk(TOP)
        vals=logits.cpu().numpy().astype(float)
        tokens=ids.tolist()
        if not np.isfinite(vals).all():
            raise ValueError('non-finite scores')
        prob=softmax(vals)
        self.entropy-=float(prob@np.log(np.maximum(prob,1e-300)))
        if self.arm in ('plain','unigram'):
            j=weighted_choice(prob,self.rng)
        elif self.arm!='raw' and any(v>=PAD for v in prefix):
            self.unavailable+=1
            j=weighted_choice(prob,self.rng)
        else:
            addr,codes=(position,tokens) if self.arm=='raw' else self.project(prefix,tokens)
            j,win=compete(prob,codes,addr,None,self.reader,self.used,self.rng)
            if win is not None:
                self.raced[addr]=win
        self.seconds+=time.perf_counter()-start
        return tokens[j]

    def forward_done(self,device):
        self.forwards+=1
        sync(device)


@torch.inference_mode()
def ar(net, initial, sampler, limit):
    generated=[]
    x=torch.tensor([initial],device=net.device)
    cache=None
    for i in range(limit):
        result=net.model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
        sampler.forward_done(net.device)
        cache=result.past_key_values
        token=sampler.draw(result.logits[0,-1],i,generated)
        if token>=PAD:
            break
        generated.append(token)
        x=torch.tensor([[token]],device=net.device)
    return generated


@torch.inference_mode()
def fast(net, initial, sampler, limit):
    """Attention is bidirectional inside each block, even for the first reveal."""
    ids,past,pads,ends=padding_plan([initial],limit,net.device)
    offset=int(ends[0])
    cols=torch.arange(ids.size(1),device=ids.device)
    generated=ids[0,offset:offset+limit]
    cache=None

    def choose(logit,pos):
        if not (0 <= pos < limit and int(generated[pos])==MASK):
            raise RuntimeError('invalid slot')
        token=sampler.draw(logit,pos,generated[:pos].tolist())
        generated[pos]=token

    def done():
        for v in generated.tolist():
            if v>=PAD:
                return v in (END,PAD)
        return True

    def finalize(start,end):
        nonlocal cache
        logits,cache=net.block_logits(ids[:,start:end],pads,cols[end-start-1:end-start],
                                      cache=cache,update=True)
        sampler.forward_done(net.device)
        if offset<=end<offset+limit and int(ids[0,end])==MASK:
            choose(logits[0,0],end-offset)

    if past:
        finalize(0,past)
    for start in range(past,ids.size(1),BLOCK):
        if done():
            break
        block=ids[:,start:start+BLOCK]
        for j in range(0,BLOCK,SUBBLOCK):
            if done():
                break
            positions=cols[j:j+SUBBLOCK]
            slots=(positions-1).clamp_min(0)
            for _ in range(SUBBLOCK):
                if done():
                    break
                available=(block[0,j:j+SUBBLOCK]==MASK)&(positions+start<offset+limit)
                indices=available.nonzero().flatten()
                if not indices.numel():
                    break
                logits,_=net.block_logits(block,pads,slots,cache=cache)
                sampler.forward_done(net.device)
                values=logits[0,:,:END+1].float().clone()
                values[:,START]=-torch.inf
                confident=values.softmax(dim=-1).amax(dim=-1)>THRESHOLD
                take=available & confident
                take[indices[0]]=True
                for loc in take.nonzero().flatten().tolist():
                    pos=start+j+loc-offset
                    if pos<0:
                        raise ValueError('model tried to rewrite prompt')
                    choose(logits[0,loc],pos)
                    if done():
                        break
        if start+BLOCK<ids.size(1) and not done():
            finalize(start,start+BLOCK)
    if not done():
        raise RuntimeError('incomplete answer')
    return visible(generated[None,:])[0]


def generate(net,row,arm,seed,green,key,limit=LIMIT,*,system=SYSTEM):
    r=reader(net.tokenizer,arm,key)
    sampler=Sampler(r,arm,seed,green)
    initial=prompt(net.tokenizer,row,system)
    sync(net.device)
    start=time.perf_counter()
    ids=(ar if net.family=='ar' else fast)(net,initial,sampler,limit)
    sync(net.device)
    seconds=time.perf_counter()-start
    text=net.tokenizer.decode(ids).strip()
    if '\ufffd' in text and len(ids)<limit:
        raise ValueError('encoding error')
    display=text.rstrip('\ufffd')
    retyped=lexical_text(display).upper().replace(' ','   ')
    if r.ids(display)!=r.ids(retyped):
        raise AssertionError('lexical retyping mismatch')
    canonical=r.ids(display)
    return dict(model=net.family,source=row['source'],arm=arm,key=key,seed=seed,
             seconds=seconds,sampler=sampler.seconds,forwards=sampler.forwards,
             decisions=sampler.decisions,unavailable=sampler.unavailable,
             entropy=sampler.entropy/max(sampler.decisions,1),
             raced=len(sampler.raced),aligned=r.matches(canonical,sampler.raced),
             prompt_tokens=len(initial),tokens=len(ids),capped=len(ids)==limit,
             incomplete_utf8=display!=text,ids=ids,text=display)


def run(data, models, out, device):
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
        green=torch.tensor(_unigram(KEY)>0,dtype=torch.float32,device=net.device)
        generate(net,WARMUP,'plain',40001,green,KEY,limit=8)
        generate(net,WARMUP,'local',40001,green,KEY,limit=8)
        if device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(device)
        count=0
        with (out/(family+'.jsonl')).open('x') as stream:
            for i,row in enumerate(rows):
                for arm in np.random.default_rng(9071+i).permutation(ARMS).tolist():
                    record=generate(net,row,arm,58000+i,green,KEY)
                    stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                    stream.flush()
                    count+=1
                print(family,i+1,'of',len(rows),'completed',count,'answers',flush=True)
        metadata['models'][family]=dict(name=name,n=count,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else None)
        (out/'run.json').write_text(json.dumps(metadata,indent=2)+'\n')
        del net,green
        gc.collect()
        if device.startswith('cuda'):
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['data','models','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--device',default='cuda')
    run(**vars(p.parse_args()))
