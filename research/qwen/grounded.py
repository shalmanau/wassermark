"""Generate clean factual flashcards for Q3. The pilot has disjoint IDs from tuning."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import platform
import resource
import time

import torch
import transformers

from research.diffusion.qwen_fact import (
    BLOCK,OPTIONS,DIFFUSION,SEED,SYSTEM,generate,metrics,save,sync,checkpoint
)
from wassermark.qwen3 import Qwen3,SOURCES,_digest


def run(data,models,out,device):
    hashes=json.loads((Path(__file__).parent/'sources.json').read_text())
    if _digest(data)!=hashes['files']['pilot']['sha256']:
        raise ValueError('only the preregistered pilot may be read')
    samples=[json.loads(line) for line in data.read_text().splitlines()]
    if len(samples)!=384 or len({r['source'] for r in samples})!=384:
        raise ValueError('expected 384 unique questions')
    out.mkdir(parents=True,exist_ok=True)
    metadata=dict(system=SYSTEM,pilot_sha256=_digest(data),start_offset=48,batch=BLOCK,seed_base=SEED,
                  options=OPTIONS,diffusion=DIFFUSION,device=device,threads=torch.get_num_threads(),
                  python=platform.python_version(),torch=str(torch.__version__),
                  transformers=transformers.__version__,families={})
    print(metadata,flush=True)
    for family in ('ar','mdlm'):
        start=time.perf_counter()
        net=Qwen3.load(checkpoint(models,family),device=device)
        if net.family!=family:
            raise ValueError('wrong model')
        # Warm up on allocated samples with a separate seed. No selection.
        sync(net.device)
        load=time.perf_counter()-start
        warmup=list(generate(net,samples[:BLOCK],start_offset=901003))
        if net.device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(net.device)
        output=out/f'{family}.jsonl'
        rows=[]
        with output.open('x') as stream:
            for src,r in zip(samples,generate(net,samples,start_offset=48),strict=True):
                if src['source']!=r['source']:
                    raise ValueError('incorrect ID')
                rows.append(r)
                stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
                if len(rows)%BLOCK==0:
                    stream.flush()
                    print(family,len(rows),'of',len(samples),round(r['seconds'],3),'seconds/example',flush=True)
        stats=metrics(rows,expected=len(samples))
        stats.update(dtype=str(net.model.dtype),revision=SOURCES[family][1],
                     fetch_and_load_seconds=load,sample_sha256=_digest(output),
                     warmup_seconds=sum(r['seconds'] for r in warmup),
                     peak_rss_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if net.device.type=='cuda':
            stats['peak_vram_bytes']=torch.cuda.max_memory_allocated(net.device)
        metadata['families'][family]=stats
        print(family,stats,flush=True)
        save(out/'stats.json',metadata)
        del net
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','models','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--device',default='cpu')
    run(**vars(p.parse_args()))
