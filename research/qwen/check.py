"""Small unmarked engineering and quality check on 24 preallocated SciQ prompts."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import time
import resource

import torch
import transformers

from research.qwen.prepare import SYSTEM, normalize
from wassermark.qwen3 import SOURCES, Qwen3


def fetch(root, family):
    import requests
    name, commit, _, _ = SOURCES[family]
    target = root / name.split('/')[-1]
    target.mkdir(parents=True,exist_ok=True)
    for f in ('config.json','tokenizer.json','model.safetensors'):
        file = target / f
        if file.is_file():
            continue
        url = f'https://huggingface.co/{name}/resolve/{commit}/{f}'
        for trial in range(3):
            try:
                with requests.get(url,timeout=(20,150),stream=True) as resp:
                    if not resp.ok:
                        raise ValueError(f'HTTP {resp.status_code}')
                    tmp=file.with_suffix('.partial')
                    with tmp.open('wb') as fp:
                        for chunk in resp.iter_content(2**20):
                            fp.write(chunk)
                    tmp.replace(file)
                break
            except (ValueError,requests.RequestException) as exc:
                print(family,f,'attempt',trial+1,type(exc).__name__,flush=True)
                if trial == 2:
                    raise RuntimeError(f'Download failed for {family}/{f}') from None
                time.sleep(2**trial)
    return target


def metrics(rows):
    n=len(rows)
    def rate(test):
        return sum(bool(test(r)) for r in rows)/n
    def repeat3(r):
        x=normalize(r['completion']).split()
        tri=list(zip(x,x[1:],x[2:]))
        return len(tri)>len(set(tri))
    sec=sum(r['seconds'] for r in rows)
    tokens=sum(r['n_tokens'] for r in rows)
    return dict(n=n,nonempty=rate(lambda r:normalize(r['completion'])),
                contains=rate(lambda r:bool(normalize(r['answer'])) and
                    ' '+normalize(r['answer'])+' ' in ' '+normalize(r['completion'])+' '),
                repeat3=rate(repeat3),limit=rate(lambda r:r['n_tokens']>=48),
                mean_tokens=tokens/n,seconds=sec,visible_tokens_per_second=tokens/sec)


def run(data,models,out,device,seed=41017):
    frozen=json.loads((Path(__file__).parent/'sources.json').read_text())
    if hashlib.sha256(data.read_bytes()).hexdigest()!=frozen['files']['tune']['sha256']:
        raise ValueError('only the 48-row tuning split is allowed')
    samples = [json.loads(s) for s in data.read_text().splitlines()][:24]
    meta={'system':SYSTEM,'seed':seed,'python':platform.python_version(),'device':device,
          'torch':torch.__version__,'threads':torch.get_num_threads(),
          'transformers':transformers.__version__,'batch':8,'families':{}}
    out.mkdir(parents=True,exist_ok=True)
    print(meta,flush=True)
    for family in ('ar','mdlm'):
        path=fetch(models,family)
        model=Qwen3.load(path,device)
        if model.family!=family:
            raise ValueError('family mismatch')
        extra={'steps':24,'block_size':16} if family=='mdlm' else {}
        if device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(device)
        print(family,'ready',flush=True)
        rows=[]
        with (out/f'{family}.jsonl').open('w') as stream:
            for src,r in zip(samples,model.generate(samples,seed=seed,system=SYSTEM,max_new_tokens=48,
                            top_k=64,temperature=0.8,batch_size=8,**extra),strict=True):
                if src['source']!=r['source']:
                    raise ValueError('question order changed')
                r['answer']=src['answer']
                rows.append(r)
                stream.write(json.dumps(r,ensure_ascii=False)+'\n')
                if len(rows)%8==0:
                    stream.flush()
                    print(family,len(rows),flush=True)
        info=metrics(rows)
        info['dtype']=str(model.model.dtype)
        info['revision']=SOURCES[family][1]
        info['peak_rss_process_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if device.startswith('cuda'):
            info['gpu']=torch.cuda.get_device_name(device)
            info['peak_vram_bytes']=torch.cuda.max_memory_allocated(device)
        meta['families'][family]=info
        print(family,info,flush=True)
        (out/'stats.json').write_text(json.dumps(meta,indent=2)+'\n')
        del model
        gc.collect()
        if device.startswith('cuda'):
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('models',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--device',default='cpu')
    run(**vars(p.parse_args()))
