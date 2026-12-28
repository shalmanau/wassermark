"""One draw per prompt plus sequential GPU encoder and CPU ordering timings."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments import cards
from wassermark.assignment import slot_key
from wassermark.fractional import mark


def profile(data,encoder,seed,batch,geometry,device):
    key=slot_key(seed,6,384)
    texts=[r['completion'] for r in data]
    if len(texts)%batch or batch%12:
        raise ValueError('incomplete batch')
    stats=[]
    cards.sync(device)
    for i in range(0,len(data),batch):
        begin=time.perf_counter()
        vectors=encoder.encode(texts[i:i+batch],batch_size=batch)
        cards.sync(device)
        mid=time.perf_counter()
        placed=[]
        for j in range(0,batch,12):
            idx=mark(vectors[j:j+12],key,geometry=geometry)
            if idx is None:
                idx=np.arange(12)
            placed.extend(data[i+j+int(k)] for k in idx)
        end=time.perf_counter()
        if sorted(r['id'] for r in placed)!=sorted(r['id'] for r in data[i:i+batch]):
            raise ValueError('lost or repeated item')
        stats.append([mid-begin,end-mid,end-begin])
    return stats


def benchmark(root,models,device='cuda'):
    report=json.loads((root/'cards.json').read_text())
    if report['metadata']['variants']!=1:
        raise ValueError('requires K=1')
    net=cards.MiniEncoder(models/'minilm',device=device)
    net.encode(['One warmup sentence.']*24,batch_size=24)
    result={'metadata':report['metadata'],'fields':['encode','permute','total'],'models':{}}
    for model in ('distilgpt2','mdlm'):
        data=[json.loads(r) for r in (root/f'{model}.jsonl').read_text().splitlines()]
        if len(data)!=120 or len({r['id'] for r in data})!=120:
            raise ValueError('wrong C1 output length')
        gen=report['generators'][model]['seconds']
        out={}
        for size in (24,12):
            cases={'U':[],'R':[]}
            profile(data[:size],net,2027,size,'U',device)
            profile(data[:size],net,2027,size,'R',device)
            if device.startswith('cuda'):
                torch.cuda.reset_peak_memory_stats(device)
            for rep in range(5):
                for geometry in ('UR' if rep%2==0 else 'RU'):
                    cases[geometry].append(profile(data,net,2027,size,geometry,device))
            for geometry,samples in cases.items():
                samples=np.asarray(samples)
                median=np.median(samples.sum(axis=1),axis=0)
                metric=dict(median_seconds_per_120=median.tolist(),
                            batch_cpu_gpu_ms=np.quantile(samples.reshape(-1,3)*1000,[.5,.95],axis=0).tolist(),
                            raw_seconds=samples.tolist())
                if device.startswith('cuda'):
                    metric['peak_allocated_mib']=torch.cuda.max_memory_allocated(device)/2**20
                if size==24:
                    metric.update(fraction=float(median[2]/gen),
                                  fraction_ready_vectors=float(median[1]/gen),passes=bool(median[2]/gen<=.1))
                out[f'{geometry}{size}']=metric
        result['models'][model]={'generation':report['generators'][model],'runs':out}
        print(model,'U relative cost',out['U24']['fraction'],flush=True)
    (root/'timing.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompts',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--out',type=Path,default=Path('.'))
    p.add_argument('--models',type=Path,default=Path('/kaggle/temp/wassermark/models'))
    args=p.parse_args()
    args.batch,args.variants,args.limit=24,1,120
    args.languages,args.generators=[],['distilgpt2','mdlm']
    cards.main(args)
    gc.collect()
    torch.cuda.empty_cache()
    benchmark(args.out,args.models,args.device)
