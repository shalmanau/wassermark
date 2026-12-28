"""Generate R2L with exactly the two earlier sampling backends."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch

from research.clock_race import paired as clocks
from research.paired_prose import run as paired

META=json.loads(Path(__file__).with_name('sources.json').read_bytes())
ARMS=('plain','local','absolute','clockmark','kgw')
LIMIT=384
KEYS=(3211,3253,3299)


def sample(net, row, kind, i, arm, tape, kgw, limit=LIMIT):
    seed=97700+i
    key=KEYS[i%3]
    system=META[kind]
    if arm in ('clockmark','kgw'):
        r=clocks.generate(net,row,arm,seed,tape,kgw,key=key,limit=limit,system=system)
    else:
        r=paired.generate(net,row,arm,seed,None,key,limit=limit,system=system)
    r['instruction']=kind
    return r


def run(data,models,out,device='cuda'):
    import transformers
    from research.qwen.q2 import fetch
    if hashlib.sha256(data.read_bytes()).hexdigest()!=META['files']['pilot']['sha256']:
        raise ValueError('input differs')
    rows=[json.loads(line) for line in data.read_text().splitlines()]
    out.mkdir(exist_ok=True,parents=True)
    metadata=dict(data=META['files']['pilot'],python=platform.python_version(),torch=torch.__version__,
                  transformers=transformers.__version__,numpy=np.__version__,temp=paired.TEMP,
                  top=paired.TOP,threshold=paired.THRESHOLD,subblock=paired.SUBBLOCK,limit=LIMIT,
                  short=META['short'],long=META['long'],keys=KEYS,
                  gpu=torch.cuda.get_device_name(device) if device.startswith('cuda') else None,models={})
    torch.manual_seed(97700)
    for family,name in [('ar','Qwen2.5-1.5B-Instruct'),('fast','Fast_dLLM_v2_1.5B')]:
        net=clocks.Qwen25.load(fetch(models,name),device=device)
        assert family==net.family
        classes=clocks.Classes(net.tokenizer)
        kgw=[clocks.KGW(key) for key in KEYS]
        for arm in ARMS:
            r=sample(net,paired.WARMUP,'short',0,arm,(classes,clocks.secret(KEYS[0])),kgw[0],8)
            json.dumps(r,allow_nan=False)
        if device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(device)
        count=0
        with (out/(family+'.jsonl')).open('x') as stream:
            for i,row in enumerate(rows):
                j=i%3
                tape=(classes,clocks.secret(KEYS[j]))
                design=[(kind,a) for kind in ('short','long') for a in ARMS]
                for pos in np.random.default_rng(94231+i).permutation(len(design)):
                    kind,arm=design[pos]
                    record=sample(net,row,kind,i,arm,tape,kgw[j])
                    stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                    stream.flush()
                    count+=1
                print(family,i+1,'of',len(rows),'completed',count,'answers',flush=True)
        metadata['models'][family]=dict(name=name,n=count,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else None)
        (out/'run.json').write_text(json.dumps(metadata,indent=2)+'\n')
        del net,tape,kgw,classes
        gc.collect()
        if device.startswith('cuda'):
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['data','models','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--device',default='cuda')
    run(**vars(p.parse_args()))
