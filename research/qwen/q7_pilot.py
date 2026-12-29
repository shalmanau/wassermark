"""One greedy 7B answer per model for all 384 SciQ pilot prompts."""
from __future__ import annotations
import gc
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time
import torch
import transformers
from research.qwen.prepare import SYSTEM
from research.qwen.check import metrics
from research.qwen7.split import load,statistics,cache_check
from wassermark.qwen25 import chat_text


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(data,models,out):
    expected=json.loads((Path(__file__).parent/'sources.json').read_bytes())['files']['pilot']['sha256']
    assert digest(data)==expected
    rows=list(map(json.loads,data.read_bytes().splitlines()))
    assert len(rows)==len(set(r['source'] for r in rows))==384
    torch.set_num_threads(2)
    torch.manual_seed(633821)
    assert torch.cuda.device_count()>=2
    devices=['cuda:0','cuda:1']
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(system=SYSTEM,python=platform.python_version(),torch=torch.__version__,threads=torch.get_num_threads(),
              transformers=transformers.__version__,devices=devices,split='pilot',scale='7B',batch=8,
              temperature=0,subblock=8,block=32,threshold=.9,max_new_tokens=48,families={})
    for family in ('ar','fast'):
        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)
        model,bridge,info=load(models,family,devices)
        ids=model.tokenizer.encode(chat_text(rows[0]['prompt'],SYSTEM),add_special_tokens=False).ids
        info['cache']=cache_check(model,(ids*64)[:64],devices)
        for device in devices:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        print(family,'ready',flush=True)
        generated=[]
        file=out/(family+'.jsonl')
        start=time.perf_counter()
        with file.open('w') as stream:
            for src,r in zip(rows,model.generate(rows,system=SYSTEM,max_new_tokens=48,batch_size=8),strict=True):
                assert r['source']==src['source'] and r['batch_size']==8
                generated.append(r)
                stream.write(json.dumps(r,ensure_ascii=False)+'\n')
                if len(generated)%32==0:
                    stream.flush()
                    print(family,len(generated),round(time.perf_counter()-start,1),'seconds',flush=True)
        info.update(metrics(generated))
        info.update(devices=statistics(devices),sample_sha256=digest(file),forwards=bridge.calls,
                    peak_rss_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        meta['families'][family]=info
        print(family,info['n'],'done',info['seconds'],flush=True)
        del model,bridge
        gc.collect()
        torch.cuda.empty_cache()
        (out/'stats.json').write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
