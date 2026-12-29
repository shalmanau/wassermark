"""S63-B: single highest-confidence slot policy with random or greedy tokens."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
import torch

from research.paired_prose.run import fast
from research.trace_s49.gpu import Recorder, prob, prompts, rows
from wassermark.qwen25 import BLOCK, PAD, START, END, MASK, SOURCES, padding_plan
from .archive import jobs

SUBBLOCK = 8
LIMIT = 320
MODEL = "Fast_dLLM_v2_1.5B"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def memory():
    values = dict(rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    path=Path("/sys/fs/cgroup/memory.stat")
    if path.exists():
        values["anon"] = int(path.read_text().split("anon ",1)[1].split()[0])
    if values["rss_kib"] > 3_500_000 or values.get("anon",0) > 15_000_000_000:
        raise MemoryError("S63-B memory budget exceeded")
    return values


def dump(path,item):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(item,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    tmp.replace(path)


def priorities(values, available, arm):
    """Use the native vocabulary for C, the exact S49 mask for B."""
    raw = values.float()
    if arm == 'B':
        raw=raw[:,:END+1].clone()
        raw[:,START]=-torch.inf
    elif arm != 'C':
        raise ValueError("unregistered policy")
    conf, mode = raw.softmax(-1).max(dim=-1)
    conf=conf.masked_fill(~available,-1.)
    loc=int(conf.argmax().item())
    if not available[loc]:
        raise ValueError("no open slot")
    return loc, conf, int(mode[loc])


@dataclass
class Pick:
    slot: int
    forward: int
    ready: bool
    token: int
    top_mass: float
    confidence: float
    options: np.ndarray
    raw: np.ndarray
    priorities: np.ndarray
    mode: int
    boundary: bool


@torch.inference_mode()
def single(net,initial,seed,arm,*,limit=LIMIT,monitor=None):
    """Single-task block diffusion. Stop only when the entire prefix is fixed."""
    if len(initial)<=BLOCK:
        raise ValueError("only the audited prompt regime is supported")
    ids,past,pads,ends=padding_plan([initial],limit,net.device)
    offset=int(ends[0])
    generated=ids[0,offset:offset+limit]
    cols=torch.arange(ids.size(1),device=ids.device)
    cache=None
    rng=np.random.default_rng(seed)
    trace=[]
    calls=0
    failed=False

    def stop():
        if failed:
            return True
        first=next((x for x in generated.tolist() if x>=PAD), None)
        return first is None or first in (PAD,END)

    def commit(values,available,start,boundary):
        nonlocal failed
        loc,conf,mode=priorities(values,available,arm)
        pos=start+loc-offset
        if not (0<=pos<limit and int(generated[pos])==MASK):
            raise ValueError("bad generation state")
        options,raw,mass,c=rows(values[loc])
        if arm=="B":
            pr=prob(raw)
            pick=min(int(np.searchsorted(np.cumsum(pr),rng.random(),side='right')),len(pr)-1)
            token=int(options[pick])
        else:
            token=mode
            if token>=PAD and token!=END:
                failed=True
        scores=np.full(SUBBLOCK,-1.,dtype=np.float32)
        scores[:len(conf)]=conf.cpu().numpy()
        ready=all(x<PAD for x in generated[:pos].tolist())
        trace.append(Pick(pos,calls,ready,token,float(mass),float(c),options,raw,scores,mode,boundary))
        generated[pos]=token
        if monitor is not None and len(trace)%32==0:
            monitor()

    def finalize(start,end):
        nonlocal cache,calls
        logits,cache=net.block_logits(ids[:,start:end],pads,cols[end-start-1:end-start],
                                      cache=cache,update=True)
        calls+=1
        if offset<=end<offset+limit:
            commit(logits[0],torch.ones(1,dtype=torch.bool,device=net.device),end,True)

    if past:
        finalize(0,past)
    for start in range(past,ids.size(1),BLOCK):
        if stop():
            break
        block=ids[:,start:start+BLOCK]
        for j in range(0,BLOCK,SUBBLOCK):
            if stop():
                break
            positions=cols[j:j+SUBBLOCK]
            slots=(positions-1).clamp_min(0)
            while not stop():
                available=(block[0,j:j+SUBBLOCK]==MASK)&(positions+start<offset+limit)
                if not available.any():
                    break
                logits,_=net.block_logits(block,pads,slots,cache=cache)
                calls+=1
                commit(logits[0],available,start+j,False)
        if start+BLOCK<ids.size(1) and not stop():
            finalize(start,start+BLOCK)
    if not stop():
        raise ValueError("missing tokens")
    raw=generated.tolist()
    frontier=next((k for k,t in enumerate(raw) if t>=PAD),len(raw))
    return raw[:frontier],trace,calls,failed


def arrays(trace):
    return dict(slot=np.array([p.slot for p in trace],dtype=np.int32),
                forward=np.array([p.forward for p in trace],dtype=np.int32),
                open=np.array([p.ready for p in trace],dtype=bool),
                chosen=np.array([p.token for p in trace],dtype=np.int32),
                mode=np.array([p.mode for p in trace],dtype=np.int32),
                boundary=np.array([p.boundary for p in trace],dtype=bool),
                top_mass=np.array([p.top_mass for p in trace],dtype=np.float32),
                confidence=np.array([p.confidence for p in trace],dtype=np.float32),
                ids=np.stack([p.options for p in trace]),
                logits=np.stack([p.raw for p in trace]),
                priorities=np.stack([p.priorities for p in trace]))


def execute(models,out,reference):
    from wassermark.live_diffusion import _load
    import transformers
    if transformers.__version__!='4.57.6':
        raise ValueError("unexpected transformer stack")
    torch.manual_seed(490053)
    torch.set_num_threads(1)
    before=memory()
    out.mkdir(exist_ok=False,parents=True)
    t0=time.perf_counter()
    net=_load(models/MODEL)
    workload=jobs()[:4]
    inputs=prompts(workload,net.tokenizer)
    meta=dict(experiment="S63-B",before=before,loaded=memory(),
              limit=LIMIT,load_seconds=time.perf_counter()-t0,revision=SOURCES[MODEL]["revision"],
              model=MODEL,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
              transformers=transformers.__version__,quantized="int8 CPU",threads=torch.get_num_threads(),
              program_sha256=digest(Path(__file__)),files={})
    first=json.loads((reference/'fast.jsonl').read_bytes().splitlines()[0])
    # Original warm-up, followed by a matched prefix from A with its own seed.
    fast(net,inputs[0],Recorder(490053),8)
    warm=fast(net,inputs[0],Recorder(workload[0]['seed']),8)
    if first['ids'][:8]!=warm:
        raise ValueError('S49-D warm-up mismatch')
    meta.update(warm_verified=len(warm))
    print("ready",meta["load_seconds"],memory(),flush=True)
    dump(out/'run.json',meta)
    for i,(job,prompt) in enumerate(zip(workload,inputs,strict=True)):
        for arm in (('B','C') if i%2==0 else ('C','B')):
            tag=arm+'-'+job['id']
            t0=time.perf_counter()
            ids,trace,calls,failed=single(net,prompt,job["seed"],arm,monitor=memory)
            elapsed=time.perf_counter()-t0
            text=net.tokenizer.decode(ids,skip_special_tokens=False).strip()
            item=dict(model="fast",arm=arm,id=job['id'],seed=job['seed'],prompt_tokens=len(prompt),
                      file=tag+'.npz',decisions=len(trace),forwards=calls,failed=failed,
                      seconds_including_trace=elapsed,ids=ids,tokens=len(ids),capped=len(ids)==LIMIT,
                      text=text.rstrip('\ufffd'),partial=text.endswith('\ufffd'),memory=memory())
            np.savez_compressed(out/item['file'],**arrays(trace))
            dump(out/(tag+'.json'),item)
            for name in (item['file'],tag+'.json'):
                meta['files'][name]=digest(out/name)
            dump(out/'run.json',meta)
            print(tag,len(ids),calls,failed,round(elapsed,2),item['memory'],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('models',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('reference',type=Path)
    args=cli.parse_args()
    execute(args.models,args.out,args.reference)
